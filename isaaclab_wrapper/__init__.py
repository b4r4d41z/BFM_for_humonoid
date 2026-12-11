from importlib import import_module

_MODULES = {
    "create_isaaclab_env": "env_factory",
    "PolicyScheduler": "policy_scheduler",
    "BFMPolicyRunner": "bfm_policy_runner",
}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    return getattr(import_module(f"{__name__}.{_MODULES[name]}"), name)

__all__ = [
    "PolicyScheduler",
    "create_isaaclab_env",
    "BFMPolicyRunner",
]
