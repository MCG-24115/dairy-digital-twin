"""The live digital twin (v2): observation feed -> specialist models -> goals -> situation ->
redistribution plan -> verification -> recommendation -> (approved) actuation.

    feed.py        what the brand can see each day (measured / reported / hidden)
    specialists.py M1 demand sensor, M2 supply, M3 network risk, M4 retailer + loyalty
    goals.py       goals as data (goals.yaml), evaluated on the twin's estimates and on the truth
    recognise.py   which situation are we in (CUSUM on the specialists' innovations + measured events)
    allocator.py   M5: the redistribution LP (hub x channel x product), infeasibility and binding limits
    verify.py      the twin's own actor engine, synced from reports, Monte Carlo check of candidate plans
    supervisor.py  Option A: the course's decision-space exploration loop (goal -> measure -> lever)
    agent.py       Option B: goal-conditioned PPO strategy agent on top of the allocator
    controller.py  reality + twin in one session: step, inject, fork, ask, apply
"""

# The Live city view (LIVE_CITY_HANDOFF.md) shipped as dtwin/live.py; that name is this package, so the module
# lives in dtwin/live/city.py and every one of its names (private ones too) is re-exported here.
from . import city as _city  # noqa: E402

globals().update({_k: _v for _k, _v in vars(_city).items() if not _k.startswith("__")})
