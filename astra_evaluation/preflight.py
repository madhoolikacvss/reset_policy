"""Inspect lab dependencies and device access without opening the motor bus."""
import importlib
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import sys

from .run import ROOT, encode


DEPENDENCIES = {
    'torch': 'torch', 'numpy': 'numpy', 'scipy': 'scipy', 'dynamixel_sdk': 'dynamixel-sdk',
    'pupil_apriltags': 'pupil-apriltags', 'gymnasium': 'gymnasium', 'matplotlib': 'matplotlib',
    'cv2': 'opencv-python', 'yaml': 'PyYAML', 'serial': 'pyserial', 'imageio': 'imageio',
}


def device(path):
    return {'path': str(path), 'exists': path.exists(), 'read_write': os.access(path, os.R_OK | os.W_OK)}


def inventory():
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src/scripts')]
    from main_sac import CAMERA_INTRINSICS, create_environment
    from reset_policy.config import config
    from reset_policy.logging.video_recorder import VIDEO_CAMERA_SERIAL
    from reset_policy.perception.cameras import CameraConfig, find_camera_by_serial
    # Verify the real factory imports. Never invoke it from preflight.
    assert callable(create_environment)
    cameras = {}
    video_devices = list(Path('/sys/class/video4linux').glob('video*'))
    for role, serial in (('tracking', CameraConfig().external_serial), ('video', VIDEO_CAMERA_SERIAL)):
        usb = sorted(str(path.parent) for path in Path('/sys/bus/usb/devices').glob('*/serial')
                     if path.read_text().strip() == serial)
        nodes = sorted(str(Path('/dev') / video.name)
                       for video in video_devices
                       if any(Path(path).resolve() in video.resolve().parents for path in usb))
        selected = find_camera_by_serial(serial)
        cameras[role] = {'serial': serial, 'usb': usb, 'sysfs_devices': nodes,
                         'selected': device(Path(selected)) if selected else None}
    return {
        'serial_port': device(Path(config.dynamixel.port_name)),
        'baudrate': config.dynamixel.baudrate, 'protocol': config.dynamixel.protocol_version,
        'motor_ids': config.motor.motor_ids, 'cameras': cameras,
        'camera_intrinsics': {'path': str(CAMERA_INTRINSICS), 'exists': CAMERA_INTRINSICS.is_file()},
        'v4l2_ctl': shutil.which('v4l2-ctl'),
    }


def main():
    versions, errors = {}, {}
    for module, distribution in DEPENDENCIES.items():
        try:
            importlib.import_module(module)
            versions[distribution] = version(distribution)
        except Exception as exc:
            errors[module] = str(exc)
    result = {'python': sys.executable, 'dependencies': versions, 'dependency_errors': errors}
    if errors:
        print(encode(result))
        return 1
    result.update(inventory())
    accessible = (result['serial_port']['read_write'] and result['v4l2_ctl']
                  and result['camera_intrinsics']['exists']
                  and all(cam['selected'] and cam['selected']['read_write']
                          for cam in result['cameras'].values()))
    print(encode(result))
    return 0 if accessible else 2


if __name__ == '__main__':
    sys.exit(main())
