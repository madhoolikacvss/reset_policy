"""
Read Hardware Error Status (address 70) from a Dynamixel motor.

Usage:
    python scripts/read_hw_status.py --motor 18
    python scripts/read_hw_status.py --motor 18 --reboot
    python scripts/read_hw_status.py --all
"""

import argparse
import os
import stat
import sys
import time
from glob import glob
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from dynamixel_sdk import *

from reset_policy.config import config


ADDR_HARDWARE_ERROR_STATUS = 70
ADDR_TORQUE_ENABLE = 64
ADDR_PRESENT_POSITION = 132
ADDR_PRESENT_CURRENT = 126
ADDR_PRESENT_VOLTAGE = 144
ADDR_PRESENT_TEMPERATURE = 146
ADDR_OPERATING_MODE = 11
ADDR_ID = 7
ADDR_BAUD_RATE = 8
ADDR_PROTOCOL_TYPE = 13
ADDR_STATUS_RETURN_LEVEL = 68

EXTENDED_POSITION_MODE = 4
TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

VALID_HW_ERROR_BITS = 0x01 | 0x04 | 0x10 | 0x20 | 0x08


def decode_hw_status(status):
    """Decode the Hardware Error Status byte."""
    if status is None:
        return ["No status"]
    errors = []
    if status & 0x01:
        errors.append("Input voltage error (0x01)")
    if status & 0x02:
        errors.append("Motor hall sensor error (0x02)")
    if status & 0x04:
        errors.append("Overheating (0x04)")
    if status & 0x08:
        errors.append("Motor encoder error (0x08)")
    if status & 0x10:
        errors.append("Electrical shock (0x10)")
    if status & 0x20:
        errors.append("Overload (0x20)")
    unknown = status & ~VALID_HW_ERROR_BITS
    if unknown:
        errors.append(f"Unknown bits 0x{unknown:02X}")
    return errors if errors else ["No error"]


def read_one(packet, port, motor_id, verbose=True):
    """Read hardware error status + diagnostic registers for one motor."""

    # Hardware Error Status (the key register)
    status, comm, error = packet.read1ByteTxRx(port, motor_id, ADDR_HARDWARE_ERROR_STATUS)

    print(f"\n{'='*60}")
    print(f"Motor {motor_id}")
    print(f"{'='*60}")

    if comm != COMM_SUCCESS:
        print(f"  [HW ERROR STATUS] COMM FAIL: {packet.getTxRxResult(comm)}")
        return None
    if error != 0:
        print(f"  [HW ERROR STATUS] PACKET ERROR: 0x{error:02X} ({packet.getRxPacketError(error)})")
        # Still print the status if we got it
        if status is not None:
            print(f"  [HW ERROR STATUS] Raw: 0x{status:02X} ({status:08b}b)")

    if status is not None:
        print(f"  [HW ERROR STATUS] Raw: 0x{status:02X} ({status:08b}b)")
        decoded = decode_hw_status(status)
        for d in decoded:
            print(f"    - {d}")

    # Additional registers for context
    if verbose:
        # Voltage
        volt_raw, c, e = packet.read2ByteTxRx(port, motor_id, ADDR_PRESENT_VOLTAGE)
        if c == COMM_SUCCESS and e == 0:
            print(f"  [Voltage]         {volt_raw * 0.1:.1f} V")

        # Temperature
        temp, c, e = packet.read1ByteTxRx(port, motor_id, ADDR_PRESENT_TEMPERATURE)
        if c == COMM_SUCCESS and e == 0:
            print(f"  [Temperature]     {temp} °C")

        # Current
        cur, c, e = packet.read2ByteTxRx(port, motor_id, ADDR_PRESENT_CURRENT)
        if c == COMM_SUCCESS and e == 0:
            if cur >= 0x8000:
                cur -= 0x10000
            print(f"  [Current]         {cur} mA")

        # Position
        pos, c, e = packet.read4ByteTxRx(port, motor_id, ADDR_PRESENT_POSITION)
        if c == COMM_SUCCESS and e == 0:
            if pos >= 0x80000000:
                pos -= 0x100000000
            print(f"  [Position]        {pos}")

        # Operating mode
        mode, c, e = packet.read1ByteTxRx(port, motor_id, ADDR_OPERATING_MODE)
        if c == COMM_SUCCESS and e == 0:
            print(f"  [Operating Mode]  {mode}")

        # Torque enable
        torque, c, e = packet.read1ByteTxRx(port, motor_id, ADDR_TORQUE_ENABLE)
        if c == COMM_SUCCESS and e == 0:
            print(f"  [Torque Enable]   {torque}")

    return status


def diagnose_one(packet, port, motor_id):
    """Run read-only SDK ping and communication-setting checks."""
    print(f"\n{'='*60}")
    print(f"Motor {motor_id} diagnostics (read-only)")
    print(f"{'='*60}")

    model, comm, error = packet.ping(port, motor_id)
    if comm == COMM_SUCCESS:
        print(f"  [PING]             OK; model number={model}; packet error=0x{error:02X}")
    elif comm == COMM_RX_TIMEOUT:
        print(f"  [PING]             TX succeeded; RX timed out (SDK code {comm}): "
              f"{packet.getTxRxResult(comm)}")
    else:
        print(f"  [PING]             FAIL (SDK code {comm}): {packet.getTxRxResult(comm)}")
        return

    registers = (
        ("ID", ADDR_ID),
        ("Baud rate code", ADDR_BAUD_RATE),
        ("Protocol type", ADDR_PROTOCOL_TYPE),
        ("Status return level", ADDR_STATUS_RETURN_LEVEL),
        ("Hardware error status", ADDR_HARDWARE_ERROR_STATUS),
    )
    for name, address in registers:
        value, comm, error = packet.read1ByteTxRx(port, motor_id, address)
        if comm != COMM_SUCCESS:
            print(f"  [{name}] {packet.getTxRxResult(comm)}")
        elif error != 0:
            print(f"  [{name}] packet error 0x{error:02X}: {packet.getRxPacketError(error)}")
        else:
            print(f"  [{name}] {value} (0x{value:02X})")


def diagnose_linux_port(port_name):
    """Report what Linux can establish about the configured USB serial port."""
    path = Path(port_name)
    print("\n=== Linux serial-device diagnostics ===")
    print(f"Configured path: {port_name}")
    print(f"Symlink: {os.readlink(path) if path.is_symlink() else '(not a symlink)'}")
    print(f"Resolved path: {os.path.realpath(port_name)}")

    if not path.exists():
        print("Device node: MISSING (the configured adapter is not currently exposed at this path)")
        candidates = sorted(glob("/dev/ttyUSB*") + glob("/dev/ttyACM*"))
        print(f"Other serial device nodes: {candidates or '(none found)'}")
        return False

    try:
        info = path.stat()
        print(f"Device node: {'character device' if stat.S_ISCHR(info.st_mode) else 'not a character device'}")
        print(f"Permissions: readable={os.access(path, os.R_OK)}, writable={os.access(path, os.W_OK)}")
    except OSError as exc:
        print(f"Device node metadata error: {type(exc).__name__}: {exc}")
        return False

    tty_name = Path(os.path.realpath(port_name)).name
    sysfs_tty = Path("/sys/class/tty") / tty_name
    if not sysfs_tty.exists():
        print(f"USB metadata: no /sys/class/tty entry found for {tty_name}")
        return True

    sysfs_device = (sysfs_tty / "device").resolve()
    print(f"Kernel device path: {sysfs_device}")
    for parent in (sysfs_device, *sysfs_device.parents):
        vendor = parent / "idVendor"
        product = parent / "idProduct"
        if vendor.exists() and product.exists():
            def attr(name):
                item = parent / name
                try:
                    return item.read_text().strip() if item.exists() else "(not reported)"
                except OSError as exc:
                    return f"(read error: {exc})"

            print("USB adapter detected by Linux:")
            print(f"  vendor_id={attr('idVendor')} product_id={attr('idProduct')}")
            print(f"  manufacturer={attr('manufacturer')} product={attr('product')}")
            print(f"  USB serial={attr('serial')}")
            return True
    print("USB metadata: tty exists, but no USB parent details were found")
    return True


def report_serial_settings(port):
    """Print the live pySerial framing and FTDI latency setting, if available."""
    ser = getattr(port, "ser", None)
    print("\n=== Active Linux serial settings ===")
    if ser is None:
        print("pySerial handle is unavailable")
    else:
        for name in ("port", "baudrate", "bytesize", "parity", "stopbits",
                     "timeout", "xonxoff", "rtscts", "dsrdtr", "dtr", "rts"):
            try:
                print(f"{name}: {getattr(ser, name)}")
            except Exception as exc:
                print(f"{name}: unavailable ({type(exc).__name__}: {exc})")

    tty_name = Path(os.path.realpath(port.getPortName())).name
    latency_path = Path("/sys/bus/usb-serial/devices") / tty_name / "latency_timer"
    try:
        print(f"FTDI latency_timer: {latency_path.read_text().strip()} ms")
    except FileNotFoundError:
        print(f"FTDI latency_timer: not exposed at {latency_path}")
    except OSError as exc:
        print(f"FTDI latency_timer: could not read ({type(exc).__name__}: {exc})")


def repeat_ping_for_observation(packet, port, motor_id, duration_s, baudrate=None):
    """Repeat harmless unicast PINGs to make brief TX/RX activity easier to see."""
    original_baudrate = port.getBaudRate()
    if baudrate is not None:
        if not port.setBaudRate(baudrate):
            print(f"[REPEATED PING] Could not set temporary adapter baud to {baudrate}")
            return
        print(f"[REPEATED PING] temporary host/U2D2 baud={baudrate}; "
              "motor settings are not changed")

    deadline = time.monotonic() + duration_s
    attempts = successes = rx_timeouts = other_failures = 0
    try:
        while time.monotonic() < deadline:
            _, comm, _ = packet.ping(port, motor_id)
            attempts += 1
            if comm == COMM_SUCCESS:
                successes += 1
            elif comm == COMM_RX_TIMEOUT:
                # The SDK reports RX timeout only after its serial write succeeded.
                rx_timeouts += 1
            else:
                other_failures += 1
            time.sleep(0.02)
    finally:
        if baudrate is not None:
            port.setBaudRate(original_baudrate)
            print(f"[REPEATED PING] restored host baud={original_baudrate}")

    print(f"\n[REPEATED PING] motor {motor_id}, duration={duration_s:.1f}s, "
          f"attempts={attempts}, replies={successes}, "
          f"TX-succeeded/RX-timeout={rx_timeouts}, other failures={other_failures}")


def diagnose_bus(packet, port, motor_ids, repeat_ping_seconds=0.0,
                 indicator_test=False):
    """Broadcast-PING once, then unicast-PING configured IDs; sends no writes."""
    print("\n=== Dynamixel bus diagnostics (read-only PINGs) ===")
    print("Broadcast PING scans all IDs; it does not change motor settings.")
    try:
        found, comm = packet.broadcastPing(port)
    except Exception as exc:
        print(f"[BROADCAST PING] exception: {type(exc).__name__}: {exc}")
    else:
        if found:
            print(f"[BROADCAST PING] responders: {found} (model number, firmware)")
        elif comm == COMM_RX_TIMEOUT:
            print(f"[BROADCAST PING] TX succeeded; no status packets received "
                  f"(SDK code {comm}).")
        else:
            print(f"[BROADCAST PING] no responders; SDK code {comm}: "
                  f"{packet.getTxRxResult(comm)}")

    for motor_id in motor_ids:
        diagnose_one(packet, port, motor_id)

    if repeat_ping_seconds > 0:
        test_baud = 9600 if indicator_test else None
        repeat_ping_for_observation(packet, port, motor_ids[0],
                                    repeat_ping_seconds, baudrate=test_baud)

    print("\nInterpretation: a detected USB adapter confirms only the PC-to-adapter link.")
    print("A PING timeout means the SDK sent a packet but received no valid motor reply.")
    print("That alone cannot distinguish an unplugged motor-side bus, missing motor power, "
          "wrong baud/protocol, or an adapter/transceiver TX/RX problem.")


def try_reboot(packet, port, motor_id):
    """Attempt a reboot and re-initialize."""
    print(f"\n[REBOOT] Attempting reboot of Motor {motor_id}...")
    comm = packet.reboot(port, motor_id)

    if comm != COMM_SUCCESS:
        print(f"[REBOOT] Communication Error: {packet.getTxRxResult(comm)}")
        return False

    print(f"[REBOOT] Successfully rebooted Motor {motor_id}.")
    time.sleep(1.0)

    # Re-initialize
    try:
        packet.write1ByteTxRx(port, motor_id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
        packet.write1ByteTxRx(port, motor_id, ADDR_OPERATING_MODE, EXTENDED_POSITION_MODE)
        packet.write1ByteTxRx(port, motor_id, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)
        print(f"[REBOOT] Motor {motor_id} re-initialized (torque enabled).")
    except Exception as e:
        print(f"[REBOOT] Re-init failed: {e}")
        return False

    # Re-read status
    print(f"[REBOOT] Re-reading hardware error status...")
    time.sleep(0.5)
    read_one(packet, port, motor_id, verbose=True)

    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motor", type=int, default=None,
                        help="Motor ID to read (16, 17, 18, 19)")
    parser.add_argument("--all", action="store_true",
                        help="Read all motors")
    parser.add_argument("--reboot", action="store_true",
                        help="Attempt reboot if a hardware error is detected")
    parser.add_argument("--diagnose", action="store_true",
                        help="Run read-only PING and communication-setting checks")
    parser.add_argument("--repeat-ping-seconds", type=float, default=0.0,
                        help="Repeat read-only PINGs to --motor for this many seconds "
                             "(useful for observing U2D2 TX/RX LEDs)")
    parser.add_argument("--indicator-test", action="store_true",
                        help="For repeated PINGs only, temporarily use 9600 baud on the adapter "
                             "to make TX activity easier to see; motor settings are unchanged")
    args = parser.parse_args()

    if args.diagnose and args.reboot:
        parser.error("--diagnose is read-only and cannot be combined with --reboot")
    if args.repeat_ping_seconds < 0:
        parser.error("--repeat-ping-seconds must be nonnegative")
    if args.repeat_ping_seconds > 0 and (not args.diagnose or args.motor is None or args.all):
        parser.error("--repeat-ping-seconds requires --diagnose and one --motor (not --all)")
    if args.indicator_test and (args.repeat_ping_seconds <= 0 or not args.diagnose):
        parser.error("--indicator-test requires --diagnose and --repeat-ping-seconds > 0")

    if args.motor is None and not args.all:
        parser.error("Provide --motor ID or --all")

    if args.diagnose:
        print(f"Port: {config.dynamixel.port_name}")
        print(f"Settings: {config.dynamixel.baudrate} baud, "
              f"Protocol {config.dynamixel.protocol_version}")
        if not diagnose_linux_port(config.dynamixel.port_name):
            print("\nStopping: Linux cannot see the configured serial device node.")
            return

    # Open port
    port = PortHandler(config.dynamixel.port_name)
    packet = PacketHandler(config.dynamixel.protocol_version)

    try:
        if not port.openPort():
            raise RuntimeError("SDK openPort() returned false")
    except Exception as exc:
        if args.diagnose:
            print(f"\n[PORT OPEN] FAIL: {type(exc).__name__}: {exc}")
            return
        raise RuntimeError("Cannot open Dynamixel port") from exc

    try:
        if not port.setBaudRate(config.dynamixel.baudrate):
            raise RuntimeError(f"SDK rejected baud rate {config.dynamixel.baudrate}")
    except Exception as exc:
        port.closePort()
        if args.diagnose:
            print(f"\n[BAUD SET] FAIL: {type(exc).__name__}: {exc}")
            return
        raise RuntimeError("Cannot set baudrate") from exc

    print(f"Port: {config.dynamixel.port_name}")
    print(f"Resolved port: {os.path.realpath(config.dynamixel.port_name)}")
    print(f"Settings: {config.dynamixel.baudrate} baud, "
          f"Protocol {config.dynamixel.protocol_version}")
    print("Port opened")

    motors = config.motor.motor_ids if args.all else [args.motor]

    if args.diagnose:
        report_serial_settings(port)
        diagnose_bus(packet, port, motors, args.repeat_ping_seconds,
                     args.indicator_test)
        port.closePort()
        print("\nPort closed.")
        return

    for m in motors:
        status = read_one(packet, port, m, verbose=True)

        if status is not None and status != 0 and args.reboot:
            try_reboot(packet, port, m)
        elif status is not None and status != 0:
            print(f"\n  Motor {m} has a hardware error. "
                  f"Re-run with --reboot to attempt recovery.")

    port.closePort()
    print("\nPort closed.")


if __name__ == "__main__":
    main()
