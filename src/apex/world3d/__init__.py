"""Our driver in MetaDrive, a 3D simulator with real vehicle physics.

MetaDrive cannot share an environment with the rest of the project, because their packages
overwrite each other. So there are two halves. `backend` and `worker` run inside MetaDrive's
environment; everything else runs in the project's own and starts the worker.
"""
