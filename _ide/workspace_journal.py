# 2026-12-11T11:28:26.316013100
import vitis

client = vitis.create_client()
client.set_workspace(path="project_coop")

platform = client.get_component(name="platform")
status = platform.build()

comp = client.get_component(name="accel_app")
comp.build()

status = platform.build()

comp.build()

status = platform.update_hw(hw_design = "$COMPONENT_LOCATION/../system_wrapper.xsa")

status = platform.build()

status = comp.clean()

status = comp.clean()

status = comp.clean()

status = comp.clean()

status = comp.clean()

status = platform.build()

comp.build()

vitis.dispose()

