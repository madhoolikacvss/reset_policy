"""
Main entry point for SAC + HER training on the reset policy environment.
"""

import argparse
from contextlib import ExitStack
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

# Perception
from reset_policy.perception.calibration import ACTIVE_CALIBRATION as BOARD_CALIBRATION, INTRINSICS as CAMERA_INTRINSICS
from reset_policy.perception.cameras import CameraConfig, CameraPair
from reset_policy.perception.object_tracker import BoardProjector, ObjectTracker, RedCubeMask
from reset_policy.perception.cube_tracker import CubeTracker

# Control
from reset_policy.control.dynamixel_executor import DynamixelExecutor
from reset_policy.control.safety_filter import SafetyFilter
from dynamixel_sdk import (
    PortHandler, PacketHandler, GroupSyncWrite,
    GroupSyncRead, COMM_SUCCESS,
)

# Environment
from reset_policy.environment.occupancy_grid import OccupancyGrid
from reset_policy.environment.reward import RewardFunction
from reset_policy.environment.observation import ObservationBuilder
from reset_policy.environment.environment import ResetPolicyEnv
from reset_policy.environment.renderer import BoardRenderer

# Training (SAC + HER)
from train_sac import create_run_directory, train as train_sac

# Config
from reset_policy.config import config


# Constants
MAX_CAMERA_FRAME_AGE = 0.35


def create_dynamixel_bus():
    """Initialize Dynamixel communication."""
    port = PortHandler(config.dynamixel.port_name)
    packet = PacketHandler(config.dynamixel.protocol_version)

    if not port.openPort():
        raise RuntimeError("Cannot open Dynamixel port")
    try:
        if not port.setBaudRate(config.dynamixel.baudrate):
            raise RuntimeError("Cannot set baudrate")

        print("Dynamixel connected")

        for motor_id in config.motor.motor_ids:
            model, comm, error = packet.ping(port, motor_id)
            if comm != COMM_SUCCESS or error:
                raise RuntimeError(f"Motor {motor_id} did not pass startup ping")
            print(
                f"Motor {motor_id}: {model}, "
                f"{packet.getTxRxResult(comm)}, "
                f"{packet.getRxPacketError(error)}"
            )

        sync_write = GroupSyncWrite(port, packet, config.dynamixel.addr_goal_position, 4)

        ADDR_PRESENT_POSITION      = config.dynamixel.addr_present_position
        ADDR_PRESENT_CURRENT       = config.dynamixel.addr_present_current
        ADDR_PRESENT_INPUT_VOLTAGE = config.dynamixel.addr_present_input_voltage
        ADDR_PRESENT_TEMPERATURE   = config.dynamixel.addr_present_temperature
        ADDR_HARDWARE_ERROR_STATUS = config.dynamixel.addr_hardware_error_status
        ADDR_PRESENT_PWM           = config.dynamixel.addr_present_pwm
        ADDR_PRESENT_VELOCITY      = config.dynamixel.addr_present_velocity
        ADDR_TORQUE_ENABLE         = config.dynamixel.addr_torque_enable

        sync_reads = {
            "positions":    GroupSyncRead(port, packet, ADDR_PRESENT_POSITION, 4),
            "currents":     GroupSyncRead(port, packet, ADDR_PRESENT_CURRENT, 2),
            "voltages":     GroupSyncRead(port, packet, ADDR_PRESENT_INPUT_VOLTAGE, 2),
            "temperatures": GroupSyncRead(port, packet, ADDR_PRESENT_TEMPERATURE, 1),
            "hw_status":    GroupSyncRead(port, packet, ADDR_HARDWARE_ERROR_STATUS, 1),
            "pwm":          GroupSyncRead(port, packet, ADDR_PRESENT_PWM, 2),
            "velocity":     GroupSyncRead(port, packet, ADDR_PRESENT_VELOCITY, 4),
            "torque":       GroupSyncRead(port, packet, ADDR_TORQUE_ENABLE, 1),
        }

        for sr in sync_reads.values():
            for motor_id in config.motor.motor_ids:
                if not sr.addParam(motor_id):
                    raise RuntimeError(f"Could not register motor {motor_id} for telemetry")

        return port, packet, sync_write, sync_reads
    except BaseException:
        port.closePort()
        raise


def create_environment(run_dir=None):
    """Transfer ownership only after every component initializes."""
    with ExitStack() as cleanup:
        result = _create_environment(cleanup, run_dir)
        cleanup.pop_all()
        return result


def _create_environment(cleanup, run_dir):
    x_min = config.environment.x_min
    x_max = config.environment.x_max
    y_min = config.environment.y_min
    y_max = config.environment.y_max
    cell_size_m = config.environment.cell_size_m

    print(f"Board bounds: x=[{x_min:.3f}, {x_max:.3f}], y=[{y_min:.3f}, {y_max:.3f}] m")
    print(f"Cell size: {cell_size_m:.3f} m")

    print("Initializing HSV cube tracker...")
    board = BoardProjector(BOARD_CALIBRATION, CAMERA_INTRINSICS)
    width, height = board.size
    cameras = CameraPair(CameraConfig(
        external_serial=board.serial, width=width, height=height,
        max_frame_age=MAX_CAMERA_FRAME_AGE,
    ))
    cleanup.callback(cameras.close)
    cube_tracker = CubeTracker(
        camera=cameras, tracker=ObjectTracker(board, RedCubeMask()),
        max_frame_age=MAX_CAMERA_FRAME_AGE,
    )

    state = cube_tracker.get_state()
    if not state.detected:
        raise RuntimeError(f"Red cube must be visible before motor initialization: {state.reason}")
    port, packet, sync_write, sync_reads = create_dynamixel_bus()
    cleanup.callback(port.closePort)

    executor = DynamixelExecutor(
        port_handler=port,
        packet_handler=packet,
        motor_ids=config.motor.motor_ids,
        group_sync_write=sync_write,
        group_sync_reads=sync_reads,
        log_dir=run_dir,
    )
    cleanup.callback(executor.shutdown)
    executor.initialize()

    grid = OccupancyGrid(
        x_min=x_min, x_max=x_max,
        y_min=y_min, y_max=y_max,
        cell_size_m=cell_size_m,
    )

    reward_function = RewardFunction()

    observation_builder = ObservationBuilder(
        cube_tracker=cube_tracker,
        executor=executor,
        x_min=x_min, x_max=x_max,
        y_min=y_min, y_max=y_max,
    )

    safety_filter = SafetyFilter(motor_ids=config.motor.motor_ids)

    env = ResetPolicyEnv(
        executor=executor,
        observation_builder=observation_builder,
        cube_tracker=cube_tracker,
        occupancy_grid=grid,
        reward_function=reward_function,
        safety_filter=safety_filter,
        render_mode="human",
        render_dir=run_dir / "renderings" if run_dir is not None else None,
        max_steps=config.environment.max_steps,
        high_current_threshold=config.environment.high_current_threshold,
        safety_penalty_weight=config.environment.safety_penalty_weight,
    )

    return env, cameras, executor, port


def main():
    """Main SAC training entry point (mirrors main.py for PPO)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to a SAC checkpoint to resume from')
    parser.add_argument('--buffer_init', type=str, default=None,
                        help='Path to a saved ReplayBuffer .npz to warm-start')
    parser.add_argument('--her_k', type=int, default=4,
                        help='Number of HER relabeled transitions per original')
    parser.add_argument('--episodes', type=int, default=config.training.episodes)
    parser.add_argument('--save_every', type=int, default=config.training.save_every)
    parser.add_argument('--render_every', type=int, default=config.training.render_every)
    args = parser.parse_args()

    if min(args.episodes, args.save_every, args.render_every) <= 0 or args.her_k < 0:
        parser.error("Episodes, save/render intervals must be positive and HER k cannot be negative")
    for path in (args.resume, args.buffer_init):
        if path is not None and not Path(path).is_file():
            parser.error(f"Training artifact not found: {path}")

    # Apply the run options before opening hardware.
    config.training.episodes = args.episodes
    config.training.save_every = args.save_every
    config.training.render_every = args.render_every
    config.training.resume_from = args.resume
    config.training.buffer_init = args.buffer_init
    config.training.her_k = args.her_k

    env = None
    cameras = None
    executor = None
    port = None

    try:
        run_dir = create_run_directory(config)
        env, cameras, executor, port = create_environment(run_dir)
        print("\nEnvironment initialized successfully")

        # Train — same call shape as PPO's `train(env, config)`
        train_sac(env, config, run_dir=run_dir)
        print("Training finished")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")

    except Exception as e:
        print(f"\nTraining stopped with error: {type(e).__name__}: {e}")
        raise

    finally:
        print("\n=== CLEANUP START ===")

        if env is not None:
            try:
                env.close()
                print("Environment closed")
            except Exception as e:
                print(f"Environment cleanup error: {e}")

        if cameras is not None:
            try:
                cameras.close()
                print("Cameras closed")
            except Exception as e:
                print(f"Camera cleanup error: {e}")

        if port is not None:
            try:
                if port.is_open:
                    port.closePort()
                    print("Port closed")
            except Exception as e:
                print(f"Port cleanup error: {e}")

        print("=== CLEANUP COMPLETE ===")


if __name__ == "__main__":
    main()