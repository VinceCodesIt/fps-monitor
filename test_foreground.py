from fps_core import Adb

a = Adb()
devices = a.list_devices()
print("devices:", devices)

if not devices:
    print("No device found — is it connected?")
else:
    serial = devices[0][0]
    result = a.get_foreground_package(serial)
    print("get_foreground_package() returned:", repr(result))