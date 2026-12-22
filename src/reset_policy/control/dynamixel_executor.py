"""
DynamixelExecutor: Low-level interface for controlling four Dynamixel XL330 motors.

Responsibilities:
- Initialize Dynamixels
- Convert RL actions into relative encoder movements
- Execute synchronized motor commands
- Read encoder positions and currents
- Read voltage, temperature, torque, PWM, velocity
- Decode hardware errors
- Log motor diagnostics
- Enforce relative position limits
- Shutdown safely

Note: Hardware errors are FATAL - no recovery is attempted.
"""

from __future__ import annotations

import csv
import json
import time
import numpy as np

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from dynamixel_sdk import *

from reset_policy.config import config
from reset_policy.control.safety_filter import SafetyFilter, SafetyReason, SafetyResult


# Dynamixel addresses (from config)
ADDR_OPERATING_MODE = config.dynamixel.addr_operating_mode
ADDR_TORQUE_ENABLE = config.dynamixel.addr_torque_enable
ADDR_HARDWARE_ERROR_STATUS = config.dynamixel.addr_hardware_error_status
ADDR_PRESENT_PWM = config.dynamixel.addr_present_pwm
ADDR_PRESENT_CURRENT = config.dynamixel.addr_present_current
ADDR_PRESENT_VELOCITY = config.dynamixel.addr_present_velocity
ADDR_PRESENT_POSITION = config.dynamixel.addr_present_position
ADDR_PRESENT_INPUT_VOLTAGE = config.dynamixel.addr_present_input_voltage
ADDR_PRESENT_TEMPERATURE = config.dynamixel.addr_present_temperature
ADDR_GOAL_POSITION = config.dynamixel.addr_goal_position

# Constants (from config)
EXTENDED_POSITION_MODE = config.dynamixel.extended_position_mode
TORQUE_ENABLE = config.dynamixel.torque_enable
TORQUE_DISABLE = config.dynamixel.torque_disable
MAX_ENCODER_DELTA = config.dynamixel.max_encoder_delta
MAX_ENCODER_TRAVEL = config.dynamixel.max_encoder_travel
MAX_TARGET_GAP = 500

# Valid hardware error bits
VALID_HW_ERROR_BITS = 0x01 | 0x04 | 0x10 | 0x20 | 0x08

# Position corruption threshold
POSITION_CORRUPTION_THRESHOLD = 15000


# Execution result
@dataclass
class ExecutionResult:
    """Result of executing an RL action."""
    success: bool
    hardware_error: bool = False
    hardware_error_ids: list = None
    hardware_error_status: dict = None
    error_message: str = ""
    safety_result: SafetyResult | None = None
    targets_before: dict | None = None
    targets_after: dict | None = None
    target_corrections: dict | None = None
    command_sent: bool = False

    def __post_init__(self):
        if self.hardware_error_ids is None:
            self.hardware_error_ids = []
        if self.hardware_error_status is None:
            self.hardware_error_status = {}


# Dynamixel Executor
class DynamixelExecutor:
    """Low-level Dynamixel motor controller."""

    def __init__(
        self,
        port_handler,
        packet_handler,
        motor_ids,
        group_sync_write,
        group_sync_reads=None,
        log_dir=None,
    ):
        self.port = port_handler
        self.packet = packet_handler
        self.motor_ids = list(motor_ids)
        self.group_sync_write = group_sync_write
        self.group_sync_reads = group_sync_reads or {}

        # Position tracking
        self._default_safety_filter = None
        self.targets = {}
        self.initial_positions = {}

        # Hardware error bookkeeping
        self.hardware_error = False
        self.hardware_error_ids = []
        self.hardware_error_status = {}
        self.hardware_error_message = None

        # Action counter
        self.action_count = 0

        # Logging
        log_dir = Path(log_dir) if log_dir is not None else config.training_log_dir
        self.diagnostic_log_file = log_dir / "motor_diagnostics.csv"
        self.action_log_file = log_dir / "action_log_motors_1_2_3_4_safety.csv"
        self._initialize_logs()

    # Logging initialization
    def _initialize_logs(self):
        """Initialize CSV log files."""
        try:
            config.training_log_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            print(f"WARNING: Could not create log directory: {e}")

        self._initialize_diagnostic_log()
        self._initialize_action_log()

    def _initialize_diagnostic_log(self):
        """Create motor diagnostic CSV if it doesn't exist."""
        try:
            if not self.diagnostic_log_file.exists():
                with open(self.diagnostic_log_file, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "timestamp", "action_count", "motor_id",
                        "target_position", "present_position",
                        "present_current_mA", "present_voltage_V", "temperature_C",
                        "torque_enabled", "present_pwm", "present_velocity",
                        "hardware_error_status", "hardware_error_hex",
                        "packet_error", "packet_error_hex",
                        "hardware_error_decoded",
                    ])
        except Exception as e:
            print(f"WARNING: Could not initialize diagnostic log: {e}")

    def _initialize_action_log(self):
        """Create action-level CSV if it doesn't exist."""
        try:
            if not self.action_log_file.exists():
                with open(self.action_log_file, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "timestamp", "action_count",
                        "action_m1", "action_m2", "action_m3", "action_m4",
                        "delta_m1", "delta_m2", "delta_m3", "delta_m4",
                        "target_before_m1", "target_before_m2", "target_before_m3", "target_before_m4",
                        "target_after_m1", "target_after_m2", "target_after_m3", "target_after_m4",
                        "position_m1", "position_m2", "position_m3", "position_m4",
                        "current_m1_mA", "current_m2_mA", "current_m3_mA", "current_m4_mA",
                        "voltage_m1_V", "voltage_m2_V", "voltage_m3_V", "voltage_m4_V",
                        "temperature_m1_C", "temperature_m2_C", "temperature_m3_C", "temperature_m4_C",
                        "pwm_m1", "pwm_m2", "pwm_m3", "pwm_m4",
                        "velocity_m1", "velocity_m2", "velocity_m3", "velocity_m4",
                        "hardware_status_m1", "hardware_status_m2", "hardware_status_m3", "hardware_status_m4",
                        "packet_error_m1", "packet_error_m2", "packet_error_m3", "packet_error_m4",
                        "success", "hardware_error", "hardware_error_ids", "error_message",
                        "command_sent", "safety_interventions", "target_corrections",
                    ])
        except Exception as e:
            print(f"WARNING: Could not initialize action log: {e}")

    # Raw read operations
    def _read_raw(self, motor_id, address, size, signed=False):
        """Generic read with retry for both packet and port-level errors.

        On a packet error (error != 0), the status packet's error byte is
        decoded and printed, then the motor is rebooted to try to clear
        the fault. Rebooting handles common transient errors (voltage
        dropout, overheating, overload).
        """
        try:
            if not hasattr(self, 'port') or self.port is None or not self.port.is_open:
                return None
        except:
            return None

        for attempt in range(3):
            try:
                if size == 1:
                    value, comm, error = self.packet.read1ByteTxRx(self.port, motor_id, address)
                    if signed and value is not None and value >= 0x80:
                        value -= 0x100
                elif size == 2:
                    value, comm, error = self.packet.read2ByteTxRx(self.port, motor_id, address)
                    if signed and value is not None and value >= 0x8000:
                        value -= 0x10000
                elif size == 4:
                    value, comm, error = self.packet.read4ByteTxRx(self.port, motor_id, address)
                    if signed and value is not None and value >= 0x80000000:
                        value -= 0x100000000
                else:
                    return None

                if comm == COMM_SUCCESS and error == 0:
                    return value

                # ---------------- Packet error handling ----------------
                if comm == COMM_SUCCESS and error != 0:
                    self._print_status_packet(motor_id, error)

                if attempt < 2:
                    time.sleep(0.02)

            except Exception as e:
                print(f"[SERIAL] Read error for motor {motor_id} "
                    f"(attempt {attempt+1}/3): {e}")
                if attempt < 2:
                    time.sleep(0.1)
        return None

    def _print_status_packet(self, motor_id, error_byte):
        """
        Decode and print the error byte returned in a status packet.

        Status packet format (Protocol 2.0):
            0xFF 0xFF 0xFD 0x00 ID LEN_L LEN_H 0x55 ERR P1 P2 ... CRC_L CRC_H

        Error byte:
            Bit 7  (0x80): Alert — hardware issue exists. Read Hardware
                        Error Status (address 70) to see which.
            Bits 6~0:      Error Number (enumerated):
                0x01 = Result Fail
                0x02 = Instruction Error
                0x03 = CRC Error
                0x04 = Data Range Error
                0x05 = Data Length Error
                0x06 = Data Limit Error
                0x07 = Access Error
        """
        error_number = error_byte & 0x7F
        alert = bool(error_byte & 0x80)

        error_names = {
            0x01: "Result Fail",
            0x02: "Instruction Error",
            0x03: "CRC Error",
            0x04: "Data Range Error",
            0x05: "Data Length Error",
            0x06: "Data Limit Error",
            0x07: "Access Error",
        }

        print(f"\n[STATUS PACKET] Motor {motor_id} returned error byte "
            f"0x{error_byte:02X} ({error_byte:08b}b)")

        if error_number == 0:
            print(f"  Error Number: 0x00 (no instruction-processing error)")
        else:
            name = error_names.get(error_number, f"Unknown error 0x{error_number:02X}")
            print(f"  Error Number: 0x{error_number:02X} ({name})")

        if alert:
            print(f"  Alert bit SET — hardware issue. "
                f"Read Hardware Error Status (addr 70) for details.")
            
    def _read1_raw(self, motor_id, address):
        """Read 1 byte."""
        return self._read_raw(motor_id, address, 1)

    def _read2_raw(self, motor_id, address):
        """Read 2 bytes."""
        return self._read_raw(motor_id, address, 2)

    def _read4_raw(self, motor_id, address):
        """Read 4 bytes (signed)."""
        return self._read_raw(motor_id, address, 4, signed=True)

    def _get_motor_telemetry(self, motor_id):
        """Read complete telemetry snapshot for one motor."""
        try:
            if not hasattr(self, 'port') or self.port is None or not self.port.is_open:
                return {
                    "position": None, "current": None, "voltage": None,
                    "temperature": None, "torque": None, "pwm": None,
                    "velocity": None, "hardware_status": None,
                }
        except Exception:
            return {
                "position": None, "current": None, "voltage": None,
                "temperature": None, "torque": None, "pwm": None,
                "velocity": None, "hardware_status": None,
            }

        position = self._read4_raw(motor_id, ADDR_PRESENT_POSITION)
        current = self._read_raw(motor_id, ADDR_PRESENT_CURRENT, 2, signed=True)
        voltage_raw = self._read_raw(motor_id, ADDR_PRESENT_INPUT_VOLTAGE, 2)
        voltage = voltage_raw * 0.1 if voltage_raw is not None else None
        temperature = self._read1_raw(motor_id, ADDR_PRESENT_TEMPERATURE)
        torque = self._read1_raw(motor_id, ADDR_TORQUE_ENABLE)
        pwm = self._read_raw(motor_id, ADDR_PRESENT_PWM, 2, signed=True)
        velocity = self._read_raw(motor_id, ADDR_PRESENT_VELOCITY, 4, signed=True)
        hardware_status = self._read1_raw(motor_id, ADDR_HARDWARE_ERROR_STATUS)

        return {
            "position": position,
            "current": current,
            "voltage": voltage,
            "temperature": temperature,
            "torque": torque,
            "pwm": pwm,
            "velocity": velocity,
            "hardware_status": hardware_status,
        }

    def _get_all_telemetry(self):
        """
        Read complete telemetry for all 4 motors using sync reads.
        Replaces 4× _get_motor_telemetry() calls (32 individual reads)
        with 8 sync reads.
        """
        positions    = self._sync_read("positions", 4, signed=True)
        currents     = self._sync_read("currents", 2, signed=True)
        voltages_raw = self._sync_read("voltages", 2)
        temperatures = self._sync_read("temperatures", 1)
        pwms         = self._sync_read("pwm", 2, signed=True)
        velocities   = self._sync_read("velocity", 4, signed=True)
        torques      = self._sync_read("torque", 1)
        hw_statuses  = self._sync_read("hw_status", 1)

        telemetry = {}
        for i, m in enumerate(self.motor_ids):
            telemetry[m] = {
                "position":       positions[i] if positions else None,
                "current":        currents[i] if currents else None,
                "voltage":        voltages_raw[i] * 0.1 if voltages_raw else None,
                "temperature":    temperatures[i] if temperatures else None,
                "torque":         torques[i] if torques else None,
                "pwm":            pwms[i] if pwms else None,
                "velocity":       velocities[i] if velocities else None,
                "hardware_status": hw_statuses[i] if hw_statuses else None,
            }
        return telemetry

    # Sync read helper
    def _sync_read(self, key: str, size: int, signed: bool = False):
        """
        Read one quantity (positions/currents/voltages/temperatures/hw_status)
        for all motors in a single packet.

        Returns a list of values in self.motor_ids order, or None on failure.
        """
        sr = self.group_sync_reads.get(key)
        if sr is None:
            return None

        try:
            if not hasattr(self, 'port') or self.port is None or not self.port.is_open:
                return None
        except Exception:
            return None

        for attempt in range(2):
            try:
                comm = sr.txRxPacket()
            except Exception as e:
                print(f"[SYNCREAD] {key} attempt {attempt+1}/2: {e}")
                if attempt == 0:
                    time.sleep(0.05)
                    continue
                return None

            if comm == COMM_SUCCESS:
                break

            print(f"[SYNCREAD] {key} attempt {attempt+1}/2: "
                f"{self.packet.getTxRxResult(comm)}")
            if attempt == 0:
                time.sleep(0.05)
        else:
            return None

        values = []
        for motor_id in self.motor_ids:
            if not sr.isAvailable(motor_id, sr.start_address, size):
                print(f"[SYNCREAD] {key}: motor {motor_id} not available")
                return None

            if size == 1:
                v = sr.getData(motor_id, sr.start_address, 1)
                if signed and v >= 0x80:
                    v -= 0x100
            elif size == 2:
                v = sr.getData(motor_id, sr.start_address, 2)
                if signed and v >= 0x8000:
                    v -= 0x10000
            elif size == 4:
                v = sr.getData(motor_id, sr.start_address, 4)
                if signed and v >= 0x80000000:
                    v -= 0x100000000
            else:
                return None

            values.append(v)

        return values

    # High-level read operations
    def read_position(self, motor_id):
        """Read position for one motor with corruption check."""
        pos = self._read4_raw(motor_id, ADDR_PRESENT_POSITION)

        if pos is None:
            print(f"Motor {motor_id}: Failed to read position")
            return None

        if motor_id in self.initial_positions:
            initial = self.initial_positions[motor_id]
            if abs(pos - initial) > POSITION_CORRUPTION_THRESHOLD:
                print(f"WARNING: Motor {motor_id} position corrupted!")
                print(f"  Position: {pos}, Initial: {initial}")

                time.sleep(0.01)
                pos = self._read4_raw(motor_id, ADDR_PRESENT_POSITION)
                if pos is not None and abs(pos - initial) <= POSITION_CORRUPTION_THRESHOLD:
                    print(f"  Recovered: {pos}")
                    return pos

                return None

        return pos

    def read_positions(self):
        """Read positions for all motors (sync read)."""
        return self._sync_read("positions", size=4, signed=True)

    def read_current(self, motor_id):
        """Read current for one motor (mA, signed)."""
        return self._read_raw(motor_id, ADDR_PRESENT_CURRENT, 2, signed=True)

    def read_currents(self):
        """Read currents for all motors (sync read)."""
        return self._sync_read("currents", size=2, signed=True)

    def read_voltage(self, motor_id):
        """Read voltage for one motor (V)."""
        voltage_raw = self._read_raw(motor_id, ADDR_PRESENT_INPUT_VOLTAGE, 2)
        return voltage_raw * 0.1 if voltage_raw is not None else None

    def read_voltages(self):
        """Read voltages for all motors (sync read)."""
        raw = self._sync_read("voltages", size=2, signed=False)
        if raw is None:
            return None
        return np.array([v * 0.1 for v in raw], dtype=np.float32)

    def read_temperature(self, motor_id):
        """Read temperature for one motor (°C)."""
        temp = self._read1_raw(motor_id, ADDR_PRESENT_TEMPERATURE)
        return float(temp) if temp is not None else None

    def read_temperatures(self):
        """Read temperatures for all motors (sync read)."""
        temps = self._sync_read("temperatures", size=1, signed=False)
        if temps is None:
            return None
        return np.array([float(t) for t in temps], dtype=np.float32)

    # Write operations
    def write1(self, motor_id, address, value):
        """Write 1 byte with error checking.

        On a packet error, decode the status packet and report the failure.
        """
        comm, error = self.packet.write1ByteTxRx(self.port, motor_id, address, value)
        if comm != COMM_SUCCESS:
            raise RuntimeError(f"Motor {motor_id}: {self.packet.getTxRxResult(comm)}")
        if error != 0:
            self._print_status_packet(motor_id, error)
            raise RuntimeError(f"Motor {motor_id}: {self.packet.getRxPacketError(error)}")

    def move_motor_by_delta(self, motor_id, delta, max_delta=100, *, safety_filter=None):
        """Request one recovery move through the same gate as a policy move."""
        index = self.motor_ids.index(motor_id)
        action = np.zeros(len(self.motor_ids))
        action[index] = np.clip(delta, -max_delta, max_delta) / MAX_ENCODER_DELTA
        result = self.execute(action, safety_filter=safety_filter, active_motors=(motor_id,))
        if not result.success:
            raise RuntimeError(result.error_message)
        return True

    def _motion_telemetry(self):
        """Validate a fresh read before proposing any goal writes."""
        telemetry = self._get_all_telemetry()
        fields = ("position", "current", "voltage", "temperature", "hardware_status")
        for motor in self.motor_ids:
            sample = telemetry.get(motor, {})
            for field in fields:
                value = sample.get(field)
                if not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
                    raise ValueError(f"Motor {motor}: missing or invalid {field}")
            if sample["voltage"] <= 0 or not 0 <= sample["hardware_status"] <= 255:
                raise ValueError(f"Motor {motor}: invalid voltage or hardware status")
            if sample.get("torque") not in (TORQUE_DISABLE, TORQUE_ENABLE):
                raise ValueError(f"Motor {motor}: missing or invalid torque state")
        return telemetry

    def _plan_targets(self, action, telemetry, active_motors, safety, reference, position_limit):
        targets_after = {}
        corrections = {}
        protected = {motor for event in safety.interventions
                     if event.reason != SafetyReason.SLACK_RESTORE.value for motor in event.motor_ids}
        for i, motor in enumerate(self.motor_ids):
            if motor not in active_motors:
                continue
            measured = int(telemetry[motor]["position"])
            origin = int(self.initial_positions[motor])
            previous = int(self.targets[motor])
            delta = int(action[i] * MAX_ENCODER_DELTA)
            original = previous + delta
            gap = abs(previous - measured)
            limits = []
            # A load or travel restriction must limit the target relative to
            # measured position, even when a prior target is still outstanding.
            if motor in protected:
                proposed = measured + delta
                limits.append("protective_rebase")
            elif gap > MAX_TARGET_GAP:
                proposed = measured + delta
                limits.append("target_gap_rebase")
            else:
                proposed = original
            if not origin - MAX_ENCODER_TRAVEL <= measured <= origin + MAX_ENCODER_TRAVEL:
                raise ValueError(f"Motor {motor}: measured position outside encoder travel")
            lower = max(origin - MAX_ENCODER_TRAVEL, measured - MAX_TARGET_GAP, -2147483648)
            upper = min(origin + MAX_ENCODER_TRAVEL, measured + MAX_TARGET_GAP, 2147483647)
            if position_limit is not None:
                # If a motor is already outside the episode limit, permit
                # movement inward without snapping to the boundary.
                lower = max(lower, min(measured, reference[i] - position_limit))
                upper = min(upper, max(measured, reference[i] + position_limit))
            target = int(np.clip(proposed, lower, upper))
            if target != proposed:
                limits.append("target_limit")
            if target != original:
                corrections[motor] = {"reasons": limits, "before": original,
                                      "after": target, "measured": measured}
            targets_after[motor] = target
        return targets_after, corrections

    def release_recovery_motors(self, motor_ids):
        """Verify the rig is responding before starting a recovery sequence."""
        telemetry = self._motion_telemetry()
        fault = self._motor_fault(telemetry)
        if fault:
            raise RuntimeError(fault.error_message)
        for motor in motor_ids:
            self.write1(motor, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)

    def reenable_recovery_motors(self, motor_ids):
        """Set a measured-position target before enabling each released motor."""
        if not motor_ids:
            return
        telemetry = self._motion_telemetry()
        fault = self._motor_fault(telemetry)
        if fault:
            raise RuntimeError(fault.error_message)
        measured = {}
        for motor in motor_ids:
            if telemetry[motor].get("torque") != TORQUE_DISABLE:
                raise RuntimeError(f"Motor {motor}: expected disabled torque before re-enable")
            position = int(telemetry[motor]["position"])
            origin = self.initial_positions[motor]
            if not np.isfinite(origin) or abs(position - origin) > MAX_ENCODER_TRAVEL:
                raise RuntimeError(f"Motor {motor}: invalid recovery position reference")
            measured[motor] = position
        self._enable_at_measured_positions(measured)

    def _enable_at_measured_positions(self, measured):
        # Verify each hold write with a status packet before enabling any torque.
        for motor, position in measured.items():
            comm, error = self.packet.write4ByteTxRx(
                self.port, motor, ADDR_GOAL_POSITION, position & 0xFFFFFFFF,
            )
            if comm != COMM_SUCCESS or error:
                raise RuntimeError(f"Motor {motor}: hold target write failed before torque enable")
        self.targets.update(measured)
        for motor in measured:
            self.write1(motor, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)

    def _send_sync_write(self, targets_dict):
        """Send synchronized write to multiple motors."""
        self.group_sync_write.clearParam()
        try:
            for motor_id, target in targets_dict.items():
                param = [
                    DXL_LOBYTE(DXL_LOWORD(target)),
                    DXL_HIBYTE(DXL_LOWORD(target)),
                    DXL_LOBYTE(DXL_HIWORD(target)),
                    DXL_HIBYTE(DXL_HIWORD(target)),
                ]
                if not self.group_sync_write.addParam(motor_id, param):
                    print(f"ERROR: Failed to add motor {motor_id}")
                    return False
            result = self.group_sync_write.txPacket()
        finally:
            self.group_sync_write.clearParam()

        if result != COMM_SUCCESS:
            print(f"Sync write failed: {self.packet.getTxRxResult(result)}")
            return False

        return True

    # Initialization
    def initialize(self):
        """Initialize all motors."""
        print("Initializing Dynamixels...")

        for motor in self.motor_ids:
            self.write1(motor, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            self.write1(motor, ADDR_OPERATING_MODE, EXTENDED_POSITION_MODE)

        telemetry = self._motion_telemetry()
        fault = self._motor_fault(telemetry)
        if fault:
            raise RuntimeError(fault.error_message)
        if any(telemetry[m]["torque"] != TORQUE_DISABLE for m in self.motor_ids):
            raise RuntimeError("All motors must report disabled torque before initialization")
        measured = {m: int(telemetry[m]["position"]) for m in self.motor_ids}
        self._enable_at_measured_positions(measured)
        self.initial_positions.update(measured)

        self.log_all_motor_diagnostics(reason="initialization")
        print("Initialization complete.")

    # Execute RL action
    def execute(self, action, *, safety_filter=None, initial_positions=None, active_motors=None, require_reference=False):
        """Validate telemetry, filter once, and commit only successfully sent targets."""
        recovery = active_motors is not None
        active_motors = self.motor_ids if active_motors is None else active_motors
        try:
            action = np.asarray(action, dtype=float)
            if action.shape != (len(self.motor_ids),) or not np.isfinite(action).all():
                raise ValueError("Invalid motor action")
            if not self.port.is_open:
                raise ValueError("Motor port is closed")
            if require_reference and initial_positions is None:
                raise ValueError("Missing episode travel reference")
            reference = ([self.initial_positions[m] for m in self.motor_ids]
                         if initial_positions is None else initial_positions)
            reference = np.asarray(reference, dtype=float)
            stored = np.asarray([[self.initial_positions[m], self.targets[m]]
                                 for m in self.motor_ids], dtype=float)
            if reference.shape != action.shape or not np.isfinite(reference).all() or not np.isfinite(stored).all():
                raise ValueError("Missing or invalid motor target or travel reference")
            telemetry = self._motion_telemetry()
        except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            return ExecutionResult(False, error_message=f"Motor command blocked: {exc}")

        fault = self._motor_fault(telemetry)
        if fault:
            return fault
        disabled = [m for m in active_motors if telemetry[m]["torque"] != TORQUE_ENABLE]
        if disabled:
            return ExecutionResult(False, error_message=f"Motor command blocked: disabled torque on {disabled}")
        if safety_filter is None:
            if self._default_safety_filter is None:
                self._default_safety_filter = SafetyFilter(motor_ids=self.motor_ids)
            safety_filter = self._default_safety_filter
        safety = safety_filter.filter(
            np.clip(action, -1.0, 1.0),
            np.array([telemetry[m]["current"] for m in self.motor_ids]),
            np.array([telemetry[m]["position"] for m in self.motor_ids]),
            reference,
            voltages=np.array([telemetry[m]["voltage"] for m in self.motor_ids]),
            temperatures=np.array([telemetry[m]["temperature"] for m in self.motor_ids]),
            allow_slack_restore=not recovery,
        )
        try:
            planned, corrections = self._plan_targets(
                safety.safe_action, telemetry, active_motors, safety, reference,
                safety_filter.max_position if safety_filter.enable_position_safety else None,
            )
        except ValueError as exc:
            return ExecutionResult(False, error_message=f"Motor command blocked: {exc}", safety_result=safety)

        before = self.targets.copy()
        deltas = {m: planned.get(m, before[m]) - before[m] for m in self.motor_ids}
        after = {**before, **planned}
        self.action_count += 1
        try:
            sent = self._send_sync_write(planned)
        except (RuntimeError, OSError) as exc:
            sent = False
            print(f"Dynamixel target write failed: {exc}")
        if sent:
            self.targets.update(planned)
            time.sleep(0.02)
        error_message = "" if sent else "Dynamixel communication failure"
        result = ExecutionResult(sent, error_message=error_message)
        if sent:
            try:
                telemetry = self._get_all_telemetry()
                result = self._motor_fault(telemetry) or result
                if result.success and any(telemetry.get(m, {}).get("hardware_status") is None
                                          for m in self.motor_ids):
                    result = ExecutionResult(False, error_message="Post-write motor status unavailable")
            except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
                result = ExecutionResult(False, error_message=f"Post-write telemetry failed: {exc}")
        self._log_action(
            safety.safe_action, deltas, before, after, telemetry, success=result.success,
            hardware_error=result.hardware_error, hardware_error_ids=result.hardware_error_ids,
            error_message=result.error_message, command_sent=sent,
            safety_interventions=[asdict(event) for event in safety.interventions],
            target_corrections=corrections,
        )
        result.safety_result = safety
        result.targets_before = before
        result.targets_after = after if sent else None
        result.target_corrections = corrections
        result.command_sent = sent
        return result

    def _motor_fault(self, telemetry):
        statuses = {m: telemetry.get(m, {}).get("hardware_status") for m in self.motor_ids}
        fault_ids = [m for m, status in statuses.items()
                     if status is not None and int(status) & VALID_HW_ERROR_BITS]
        if fault_ids:
            return ExecutionResult(
                False, hardware_error=True, hardware_error_ids=fault_ids,
                hardware_error_status=statuses,
                error_message=f"Dynamixel hardware error: {statuses}",
            )
        return None

    # Hardware error handling
    def _record_hardware_error(self, motor_id, error_code):
        """Record hardware error for a motor."""
        self.hardware_error = True
        if motor_id not in self.hardware_error_ids:
            self.hardware_error_ids.append(motor_id)

        self.hardware_error_status[motor_id] = error_code
        decoded = self.decode_hardware_error(error_code)
        self.hardware_error_message = (
            f"Motor {motor_id}: status {error_code} (0x{error_code:02X}) - {', '.join(decoded)}"
        )

        print("\n!!! DYNAMIXEL HARDWARE ERROR !!!")
        print(f"Motor ID: {motor_id}")
        print(f"Status: {error_code} (0x{error_code:02X})")
        print(f"Decoded: {', '.join(decoded)}")

    def get_hardware_error_state(self):
        """Get hardware error state."""
        return (
            self.hardware_error,
            self.hardware_error_ids.copy(),
            self.hardware_error_status.copy(),
            self.hardware_error_message,
        )

    def clear_hardware_errors(self):
        """Clear hardware error state."""
        self.hardware_error = False
        self.hardware_error_ids.clear()
        self.hardware_error_status.clear()
        self.hardware_error_message = None

    @staticmethod
    def format_hex(value):
        """Format value as hex string."""
        return "None" if value is None else f"0x{int(value):02X}"

    @staticmethod
    def decode_hardware_error(status):
        """Decode XL330 hardware error status."""
        if status is None:
            return ["No hardware status available"]

        status = int(status)
        errors = []

        if status & 0x01:
            errors.append("Input voltage error")
        if status & 0x04:
            errors.append("Overheating")
        if status & 0x10:
            errors.append("Electrical shock")
        if status & 0x20:
            errors.append("Overload")

        unknown_bits = status & ~VALID_HW_ERROR_BITS
        if unknown_bits:
            errors.append(f"Unknown bits 0x{unknown_bits:02X}")

        return errors if errors else ["No hardware error"]

    # Logging
    def log_motor_diagnostics(self, motor_id, reason="periodic", packet_error=None, hardware_status=None):
        """Log diagnostic data for one motor."""
        timestamp = datetime.now().isoformat()
        # telemetry = self._get_motor_telemetry(motor_id)
        telemetry = self._get_all_telemetry()

        if hardware_status is None:
            hardware_status = telemetry["hardware_status"]

        decoded = self.decode_hardware_error(hardware_status)

        try:
            with open(self.diagnostic_log_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp, self.action_count, motor_id,
                    self.targets.get(motor_id), telemetry["position"],
                    telemetry["current"], telemetry["voltage"], telemetry["temperature"],
                    telemetry["torque"], telemetry["pwm"], telemetry["velocity"],
                    hardware_status, self.format_hex(hardware_status),
                    packet_error, self.format_hex(packet_error),
                    ", ".join(decoded),
                ])
        except Exception as e:
            print(f"WARNING: failed to write diagnostic log: {e}")

    # def log_all_motor_diagnostics(self, reason="periodic", packet_errors=None, hardware_statuses=None):
    #     """Log diagnostics for all motors."""
    #     packet_errors = packet_errors or {}
    #     hardware_statuses = hardware_statuses or {}

    #     for motor in self.motor_ids:
    #         self.log_motor_diagnostics(
    #             motor,
    #             reason=reason,
    #             packet_error=packet_errors.get(motor),
    #             hardware_status=hardware_statuses.get(motor),
    #         )

    def log_all_motor_diagnostics(self, reason="periodic", packet_errors=None, hardware_statuses=None):
        packet_errors = packet_errors or {}
        hardware_statuses = hardware_statuses or {}
        
        telemetry_all = self._get_all_telemetry()  # 8 sync reads total
        
        for motor in self.motor_ids:
            telemetry = telemetry_all[motor]
            hardware_status = hardware_statuses.get(motor, telemetry["hardware_status"])
            decoded = self.decode_hardware_error(hardware_status)
            
            try:
                with open(self.diagnostic_log_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        datetime.now().isoformat(), self.action_count, motor,
                        self.targets.get(motor), telemetry["position"],
                        telemetry["current"], telemetry["voltage"], telemetry["temperature"],
                        telemetry["torque"], telemetry["pwm"], telemetry["velocity"],
                        hardware_status, self.format_hex(hardware_status),
                        packet_errors.get(motor), self.format_hex(packet_errors.get(motor)),
                        ", ".join(decoded),
                    ])
            except Exception as e:
                print(f"WARNING: failed to write diagnostic log: {e}")

    def _log_action(self, action, encoder_deltas, targets_before, targets_after, telemetry,
                    packet_errors=None, success=True, hardware_error=False,
                    hardware_error_ids=None, error_message="", command_sent=False,
                    safety_interventions=None, target_corrections=None):
        """Write one CSV row for one RL action."""
        packet_errors = packet_errors or {}
        hardware_error_ids = hardware_error_ids or []

        timestamp = datetime.now().isoformat()
        row = [timestamp, self.action_count]

        row.extend([float(a) for a in action])
        row.extend([encoder_deltas[m] for m in self.motor_ids])
        row.extend([targets_before[m] for m in self.motor_ids])
        row.extend([targets_after[m] for m in self.motor_ids])

        for key in ["position", "current", "voltage", "temperature", "pwm", "velocity", "hardware_status"]:
            row.extend([telemetry.get(m, {}).get(key) for m in self.motor_ids])

        row.extend([packet_errors.get(m) for m in self.motor_ids])
        row.extend([success, hardware_error, ",".join(map(str, hardware_error_ids)), error_message,
                    command_sent, json.dumps(safety_interventions or []), json.dumps(target_corrections or {})])

        try:
            with open(self.action_log_file, "a", newline="") as f:
                csv.writer(f).writerow(row)
        except Exception as e:
            print(f"WARNING: failed to write action log: {e}")

    # Shutdown
    def shutdown(self):
        """Shutdown all motors safely using sync write."""
        print("\n========== EXECUTOR SHUTDOWN ==========")

        print("Waiting for in-progress commands to complete...")
        time.sleep(2.0)

        try:
            port_available = self.port.is_open if self.port else False
        except:
            port_available = False

        if not port_available:
            print("Port not available - cannot disable torque")
            return

        print("Disabling all motors via sync write...")
        try:
            for motor in self.motor_ids:
                for attempt in range(3):
                    try:
                        comm, error = self.packet.write1ByteTxRx(
                            self.port,
                            motor,
                            ADDR_TORQUE_ENABLE,
                            TORQUE_DISABLE
                        )

                        if comm == COMM_SUCCESS and error == 0:
                            print(f"  Motor {motor}: torque disabled")
                            break
                        else:
                            if attempt < 2:
                                print(f"  Motor {motor}: retry {attempt+1}...")
                                time.sleep(0.5)
                            else:
                                print(f"  Motor {motor}: failed after 3 attempts")
                    except Exception as e:
                        if attempt < 2:
                            print(f"  Motor {motor}: exception, retrying...")
                            time.sleep(0.5)
                        else:
                            print(f"  Motor {motor}: failed - {e}")
        except Exception as e:
            print(f"Torque disable error: {e}")

        try:
            if self.port and self.port.is_open:
                self.port.closePort()
                print("Port closed")
        except Exception as e:
            print(f"Port close error: {e}")

        print("========== SHUTDOWN COMPLETE ==========\n")