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
import time
import numpy as np

from dataclasses import dataclass
from datetime import datetime

from dynamixel_sdk import *

from reset_policy.config import config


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
        *, strict=False, before_write=None, log_dir=None,
    ):
        self.port = port_handler
        self.packet = packet_handler
        self.motor_ids = list(motor_ids)
        self.group_sync_write = group_sync_write
        self.group_sync_reads = group_sync_reads or {}
        self.strict = strict
        self.before_write = before_write
        self.log_dir = log_dir if log_dir is not None else config.training_log_dir

        # Position tracking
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
        self.diagnostic_log_file = self.log_dir / "motor_diagnostics.csv"
        self.action_log_file = self.log_dir / "action_log.csv"
        self._initialize_logs()

    # Logging initialization
    def _initialize_logs(self):
        """Initialize CSV log files."""
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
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
                        "action_m16", "action_m17", "action_m18", "action_m19",
                        "delta_m16", "delta_m17", "delta_m18", "delta_m19",
                        "target_before_m16", "target_before_m17", "target_before_m18", "target_before_m19",
                        "target_after_m16", "target_after_m17", "target_after_m18", "target_after_m19",
                        "position_m16", "position_m17", "position_m18", "position_m19",
                        "current_m16_mA", "current_m17_mA", "current_m18_mA", "current_m19_mA",
                        "voltage_m16_V", "voltage_m17_V", "voltage_m18_V", "voltage_m19_V",
                        "temperature_m16_C", "temperature_m17_C", "temperature_m18_C", "temperature_m19_C",
                        "pwm_m16", "pwm_m17", "pwm_m18", "pwm_m19",
                        "velocity_m16", "velocity_m17", "velocity_m18", "velocity_m19",
                        "hardware_status_m16", "hardware_status_m17", "hardware_status_m18", "hardware_status_m19",
                        "packet_error_m16", "packet_error_m17", "packet_error_m18", "packet_error_m19",
                        "success", "hardware_error", "hardware_error_ids", "error_message",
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
                    self._try_reboot(motor_id)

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
            
    def _try_reboot(self, motor_id):
        """
        Reboot a motor and re-initialize it.
        Always called on packet error (software or hardware).
        """
        if self.strict:
            return False
        print(f"  Attempting reboot of Motor {motor_id}...")
        dxl_comm_result = self.packet.reboot(self.port, motor_id)

        if dxl_comm_result != COMM_SUCCESS:
            print(f"  Communication Error: {self.packet.getTxRxResult(dxl_comm_result)}")
            return False

        print(f"  Successfully rebooted Dynamixel ID: {motor_id}.")

        # Wait for boot to complete
        time.sleep(0.5)

        # Re-initialize: torque off → set mode → torque on
        try:
            self.write1(motor_id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            self.write1(motor_id, ADDR_OPERATING_MODE, EXTENDED_POSITION_MODE)
            self.write1(motor_id, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)

            # Sync target to current position so the first write
            # after reboot doesn't command a big jump.
            pos = self.read_position(motor_id)
            if pos is not None:
                self.targets[motor_id] = pos
                print(f"  Motor {motor_id} re-initialized (target synced to {pos}).")
            else:
                print(f"  Motor {motor_id} re-initialized (could not read position).")
        except Exception as e:
            print(f"  Motor {motor_id} re-init failed: {e}")
            return False

        return True
    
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
                if not self.strict:
                    self._try_reboot(motor_id)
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
        if self.strict:
            raise RuntimeError("Strict executor requires synchronized position reads")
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

                print(f"  Attempting position fix...")
                self._write_goal_position_direct(motor_id, initial)
                time.sleep(0.1)
                pos = self._read4_raw(motor_id, ADDR_PRESENT_POSITION)
                if pos is not None and abs(pos - initial) <= POSITION_CORRUPTION_THRESHOLD:
                    print(f"  Fixed: {pos}")
                    return pos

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

        On a packet error, decode the status packet, print it, and try
        a reboot to clear transient faults.
        """
        comm, error = self.packet.write1ByteTxRx(self.port, motor_id, address, value)
        if comm != COMM_SUCCESS:
            raise RuntimeError(f"Motor {motor_id}: {self.packet.getTxRxResult(comm)}")
        if error != 0:
            self._print_status_packet(motor_id, error)
            self._try_reboot(motor_id)
            raise RuntimeError(f"Motor {motor_id}: {self.packet.getRxPacketError(error)}")

    def _write_goal_position_direct(self, motor_id, target_position):
        """Write goal position with error handling."""
        target_position = int(np.clip(target_position, -2147483648, 2147483647))

        comm, error = self.packet.write4ByteTxRx(
            self.port, motor_id, ADDR_GOAL_POSITION, target_position
        )

        if comm != COMM_SUCCESS or error != 0:
            print(f"Motor {motor_id}: Write failed")
            return False

        self.targets[motor_id] = target_position
        return True

    def move_motor_by_delta(self, motor_id, delta, max_delta=100):
        """Move a single motor by encoder delta."""
        delta = max(-max_delta, min(max_delta, delta))

        if motor_id in self.targets:
            self.targets[motor_id] += delta

            lower_limit = self.initial_positions[motor_id] - MAX_ENCODER_TRAVEL
            upper_limit = self.initial_positions[motor_id] + MAX_ENCODER_TRAVEL
            self.targets[motor_id] = int(np.clip(
                self.targets[motor_id], lower_limit, upper_limit
            ))

        return self._send_sync_write({motor_id: self.targets[motor_id]})

    def _send_sync_write(self, targets_dict):
        """Send synchronized write to multiple motors."""
        self.group_sync_write.clearParam()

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

        if self.before_write is not None:
            self.before_write()
        result = self.group_sync_write.txPacket()
        self.group_sync_write.clearParam()

        if result != COMM_SUCCESS:
            print(f"Sync write failed: {self.packet.getTxRxResult(result)}")
            return False

        return True

    # Initialization
    def initialize(self):
        """Initialize all motors."""
        print("Initializing Dynamixels...")
        if self.strict:
            self._initialize_strict()
            return

        for motor in self.motor_ids:
            self.write1(motor, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            self.write1(motor, ADDR_OPERATING_MODE, EXTENDED_POSITION_MODE)
            self.write1(motor, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)

            pos = self.read_position(motor)
            if pos is None:
                raise RuntimeError(f"Could not read initial position of motor {motor}")

            self.initial_positions[motor] = pos
            self.targets[motor] = pos
            print(f"Motor {motor}: initial position = {pos}")

        self.log_all_motor_diagnostics(reason="initialization")
        print("Initialization complete.")

    def _initialize_strict(self):
        # Seed the goal with the measured position before enabling torque.
        for motor in self.motor_ids:
            self.before_write()
            self.write1(motor, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            self.before_write()
            self.write1(motor, ADDR_OPERATING_MODE, EXTENDED_POSITION_MODE)
        positions = self.read_positions()
        if positions is None:
            raise RuntimeError("Cannot read positions with torque disabled")
        for motor, position in zip(self.motor_ids, positions):
            self.before_write()
            if not self._write_goal_position_direct(motor, position):
                raise RuntimeError(f"Cannot align the initial target for motor {motor}")
            self.initial_positions[motor] = position
        telemetry = self.check_required_telemetry()
        for motor, data in telemetry.items():
            if data["temperature"] >= config.safety.temp_critical or data["voltage"] <= config.safety.critical_voltage:
                raise RuntimeError(f"Motor {motor} reached a critical temperature or voltage threshold")
        for motor in self.motor_ids:
            self.before_write()
            self.write1(motor, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)
        self.log_all_motor_diagnostics(reason="initialization")

    def check_required_telemetry(self):
        """Read the registers required for a safe hold or movement."""
        telemetry = self._get_all_telemetry()
        missing = self._missing_required_telemetry(telemetry)
        if missing:
            raise RuntimeError(f"Missing required motor telemetry: {missing}")
        errors = {motor: data["hardware_status"] for motor, data in telemetry.items()
                  if data["hardware_status"]}
        if errors:
            raise RuntimeError(f"Dynamixel hardware error: {errors}")
        return telemetry

    @staticmethod
    def _missing_required_telemetry(telemetry):
        required = ("position", "current", "voltage", "temperature", "hardware_status", "torque")
        return [(motor, key) for motor, data in telemetry.items()
                for key in required if data[key] is None or not np.isfinite(data[key])]

    # Execute RL action
    def execute(self, action):
        """Execute RL action."""
        if len(action) != len(self.motor_ids):
            raise ValueError("Action dimension does not match motors")

        try:
            if not hasattr(self, 'port') or self.port is None or not self.port.is_open:
                print("ERROR: Port is closed - cannot execute action")
                return ExecutionResult(
                    success=False,
                    error_message="Port is closed"
                )
        except:
            print("ERROR: Port not available - cannot execute action")
            return ExecutionResult(
                success=False,
                error_message="Port not available"
            )

        self.action_count += 1
        action = np.asarray(action, dtype=np.float32)

        print(f"\n{'='*60}")
        print(f"RL ACTION #{self.action_count}")
        print(f"raw action: {action}")
        print("=" * 60)

        # Save targets before
        targets_before = {m: int(self.targets[m]) for m in self.motor_ids}

        # --- SYNC READ: get all positions once (replaces 4 individual reads) ---
        if self.strict:
            telemetry = self.check_required_telemetry()
            current_positions = [telemetry[m]["position"] for m in self.motor_ids]
            if any(telemetry[m]["torque"] != TORQUE_ENABLE for m in self.motor_ids):
                raise RuntimeError("Torque unexpectedly disabled before movement")
        else:
            current_positions = self.read_positions()

        # Convert action to encoder deltas with target gap reset
        encoder_deltas = {}
        targets_after = {}

        MAX_ALLOWED_GAP = 500

        for i, (motor, action_val) in enumerate(zip(self.motor_ids, action)):
            action_val = np.clip(action_val, -1.0, 1.0)
            encoder_delta = int(action_val * MAX_ENCODER_DELTA)
            encoder_deltas[motor] = encoder_delta

            # Use pre-read position from sync read
            current_pos = current_positions[i] if current_positions is not None else None

            if current_pos is not None:
                if self.strict and abs(current_pos - self.initial_positions[motor]) > POSITION_CORRUPTION_THRESHOLD:
                    raise RuntimeError(f"Invalid position for motor {motor}: {current_pos}")
                current_target = self.targets.get(motor, current_pos)
                gap = abs(current_target - current_pos)

                if gap > MAX_ALLOWED_GAP:
                    # print(f"  Motor {motor}: Target gap {gap} > {MAX_ALLOWED_GAP}, resetting target {current_target} -> {current_pos}")
                    self.targets[motor] = current_pos
                    current_target = current_pos

                self.targets[motor] = current_target + encoder_delta
            else:
                print(f"  Motor {motor}: Cannot read position, using accumulated target")
                self.targets[motor] = self.targets.get(motor, 0) + encoder_delta

            lower_limit = self.initial_positions[motor] - MAX_ENCODER_TRAVEL
            upper_limit = self.initial_positions[motor] + MAX_ENCODER_TRAVEL
            self.targets[motor] = int(np.clip(self.targets[motor], lower_limit, upper_limit))
            targets_after[motor] = self.targets[motor]

            # print(f"  Motor {motor}: action={action_val:+.5f} "
            #     f"delta={encoder_delta:+d} "
            #     f"target={targets_before[motor]} -> {self.targets[motor]}")

        # Send synchronized command
        if not self._send_sync_write(targets_after):
            print("\n!!! COMMUNICATION FAILURE !!!")
            # telemetry = {m: self._get_motor_telemetry(m) for m in self.motor_ids}
            telemetry = self._get_all_telemetry()
            self._log_action(
                action, encoder_deltas, targets_before, targets_after, telemetry,
                success=False, error_message="Communication failure"
            )
            raise RuntimeError("Dynamixel communication failure")

        time.sleep(0.02)

        # --- SYNC READ: hardware error status for all motors at once ---

        # hw_statuses = self._sync_read("hw_status", size=1)

        hardware_error_ids = []
        hardware_error_status = {}
        packet_errors = {}
        # Read telemetry (per-motor, unchanged)
        try:
            # telemetry = {m: self._get_motor_telemetry(m) for m in self.motor_ids}
            telemetry = self._get_all_telemetry()
        except Exception as e:
            print(f"ERROR: Could not read telemetry: {e}")
            return ExecutionResult(
                success=False,
                error_message=f"Could not read telemetry: {e}"
            )
        

        for motor in self.motor_ids:
            status = telemetry[motor]["hardware_status"]
            hardware_error_status[motor] = status
            if status is not None and status & (0xff if self.strict else VALID_HW_ERROR_BITS):
                hardware_error_ids.append(motor)

        # Handle hardware errors
        if hardware_error_ids:
            message = (f"Dynamixel hardware error. Motors: {hardware_error_ids}. "
                    f"Status: {hardware_error_status}")
            print("\n" + "!" * 40)
            print(f"HARDWARE ERROR DURING ACTION #{self.action_count}")
            print(message)
            print("!" * 40)

            self._log_action(
                action, encoder_deltas, targets_before, targets_after, telemetry,
                packet_errors=packet_errors, success=False, hardware_error=True,
                hardware_error_ids=hardware_error_ids, error_message=message
            )

            return ExecutionResult(
                success=False,
                hardware_error=True,
                hardware_error_ids=hardware_error_ids,
                hardware_error_status=hardware_error_status,
                error_message=message,
            )

        if self.strict and (missing := self._missing_required_telemetry(telemetry)):
            message = f"Missing required telemetry after movement: {missing}"
            self._log_action(action, encoder_deltas, targets_before, targets_after, telemetry,
                             success=False, error_message=message)
            return ExecutionResult(success=False, error_message=message)

        # Success
        self._log_action(
            action, encoder_deltas, targets_before, targets_after, telemetry,
            packet_errors=packet_errors, success=True
        )

        # Print telemetry
        # print(f"\nACTION #{self.action_count} TELEMETRY")
        # for motor in self.motor_ids:
        #     t = telemetry[motor]
        #     print(f"  Motor {motor}: pos={t['position']} target={self.targets[motor]} "
        #         f"current={t['current']}mA voltage={t['voltage']}V "
        #         f"temp={t['temperature']}°C PWM={t['pwm']} "
        #         f"velocity={t['velocity']} HW={t['hardware_status']}")

        # print(f"  ACTION #{self.action_count} SUCCESS")

        return ExecutionResult(success=True)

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
                    hardware_error_ids=None, error_message=""):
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
            row.extend([telemetry[m][key] for m in self.motor_ids])

        row.extend([packet_errors.get(m) for m in self.motor_ids])
        row.extend([success, hardware_error, ",".join(map(str, hardware_error_ids)), error_message])

        try:
            with open(self.action_log_file, "a", newline="") as f:
                csv.writer(f).writerow(row)
        except Exception as e:
            print(f"WARNING: failed to write action log: {e}")

    # Shutdown
    def shutdown_once(self):
        if not getattr(self, '_shutdown_done', False):
            self._shutdown_done = True
            self.shutdown()

    def shutdown(self):
        """Shutdown all motors safely using sync write."""
        print("\n========== EXECUTOR SHUTDOWN ==========")

        if not self.strict:
            print("Waiting for in-progress commands to complete...")
            time.sleep(2.0)

        try:
            port_available = self.port.is_open if self.port else False
        except:
            port_available = False

        if not port_available:
            if self.strict:
                raise RuntimeError("Port unavailable, torque disable unconfirmed")
            print("Port not available - cannot disable torque")
            return

        print("Disabling torque on each motor...")
        confirmed = set()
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
                            confirmed.add(motor)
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

        if self.strict and confirmed != set(self.motor_ids):
            raise RuntimeError(f"Torque disable unconfirmed for {set(self.motor_ids) - confirmed}")
        print("========== SHUTDOWN COMPLETE ==========\n")