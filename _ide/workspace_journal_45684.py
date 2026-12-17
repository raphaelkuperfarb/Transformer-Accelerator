# 2026-12-11T06:28:47.258817700
import vitis

client = vitis.create_client()
client.set_workspace(path="project_coop")

# 2026-12-11T06:28:47.258817700
import vitis

client = vitis.create_client()
client.set_workspace(path="project_coop")

platform = client.create_platform_component(name = "platform",hw_design = "$COMPONENT_LOCATION/../system_wrapper.xsa",os = "standalone",cpu = "psu_cortexa53_0",domain_name = "standalone_psu_cortexa53_0",architecture = "64-bit",compiler = "gcc")

comp = client.create_app_component(name="accel_app",platform = "$COMPONENT_LOCATION/../platform/export/platform/platform.xpfm",domain = "standalone_psu_cortexa53_0",template = "hello_world")

platform = client.get_component(name="platform")
status = platform.build()

comp = client.get_component(name="accel_app")
comp.set_app_config(key = "USER_COMPILE_SOURCES", values = ["accel_server.c", "platform.c"])

vitis.dispose()

vitis.dispose()

