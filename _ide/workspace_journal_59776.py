# 2026-12-11T06:15:23.018358
import vitis

client = vitis.create_client()
client.set_workspace(path="project_coop")

platform = client.create_platform_component(name = "platform",hw_design = "$COMPONENT_LOCATION/../system_wrapper.xsa",os = "standalone",cpu = "psu_cortexa53_0",domain_name = "standalone_psu_cortexa53_0",architecture = "64-bit",compiler = "gcc")

vitis.dispose()

