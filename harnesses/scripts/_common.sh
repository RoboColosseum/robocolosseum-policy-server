# Shared by the setup_*_env.sh scripts: the YAM kinematics every adapter uses.
# The URDF solver comes from the CaP-X plugin, at the commit the Policy Server's
# capx extra pins. Only that module is used, so the plugin is installed without
# its dependencies and cannot pull in another framework.
CAPX_PLUGIN="inspect-robots-capx @ git+https://github.com/supernoooo/inspect-robots.git@9195825fe6ff63d12056caaa2025415aae99429c#subdirectory=plugins/inspect-robots-capx"
install_kinematics() {
    uv pip install --python "$1" --no-deps "$CAPX_PLUGIN"
    uv pip install --python "$1" "placo>=0.9.6,<0.9.16" "cmeel-urdfdom>=4,<5" "cmeel-tinyxml2<11"
}
