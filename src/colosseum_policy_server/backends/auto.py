"""Dispatch registered model types without changing existing VLA adapters."""
from .vla import VLABackend
from .inspect_agent import InspectAgentBackend
from .inspect_capx import InspectCapxBackend, is_capx
from .harness import HarnessBackend, is_harness


class AutoBackend:
    def __init__(self, options):
        self.options, self.active = dict(options), None

    async def start_session(self, model, request):
        if self.active is not None:
            raise RuntimeError('Previous model session has not closed')
        shared = {key: value for key, value in self.options.items() if key not in {'llm', 'vla', 'capx', 'dreamlabs', 'harness'}}
        if model.backend_options.get('backend') == 'dreamlabs':
            from .dreamlabs import DreamLabsBackend
            from ..model_adapters.robots import session_robot
            robot = session_robot(model, request, self.options)
            if model.model_type != 'vla' or robot not in {'yam', 'bi_so101', 'franka'}:
                raise ValueError('Dream Labs requires a bimanual YAM, bimanual SO101 or Franka VLA session')
            self.active = DreamLabsBackend({**shared, **self.options.get('dreamlabs', {}), 'robot_type': robot})
            await self.active.start_session(model, request)
        elif is_harness(model):
            # The rig options of the shared llm mapping apply; its effort is the tool-calling
            # agent's, and a harness takes its own from the harness mapping (default medium).
            llm = {key: value for key, value in self.options.get('llm', {}).items() if key != 'effort'}
            self.active = HarnessBackend({**shared, **llm, **self.options.get('harness', {})})
            await self.active.start_session(model, request)
        elif is_capx(model):
            self.active = InspectCapxBackend(
                {**shared, **self.options.get('llm', {}), **self.options.get('capx', {})})
            await self.active.start_session(model, request)
        elif model.model_type == 'llm' or model.endpoint == 'inprocess://inspect-agent':
            self.active = InspectAgentBackend({**shared, **self.options.get('llm', {})})
            await self.active.start_session(model, request)
        else:
            self.active = VLABackend({**shared, **self.options.get('vla', {})})
            await self.active.start_session(model, request)

    async def infer(self, model, observation):
        if self.active is None:
            raise RuntimeError('Model session is not prepared')
        return await self.active.infer(model, observation)

    @property
    def recording_evidence(self):
        return getattr(self.active, 'recording_evidence', None)

    async def drain_recording(self):
        drain = getattr(self.active, 'drain_recording', None)
        return await drain() if drain is not None else None

    @property
    def control_mode(self):
        return getattr(self.active, 'control_mode', 'joint_pos')

    @property
    def observation_extras(self):
        return getattr(self.active, 'observation_extras', ())

    @property
    def internal_action_dim(self):
        return getattr(self.active, 'internal_action_dim', None)

    async def end_session(self):
        active, self.active = self.active, None
        if active is not None and hasattr(active, 'end_session'):
            await active.end_session()


def create_backend(options):
    return AutoBackend(options)
