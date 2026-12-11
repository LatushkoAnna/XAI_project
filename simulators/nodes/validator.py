import ast


ALLOWED_IMPORTS = {
    "__future__", "array", "bisect", "collections", "decimal", "fractions",
    "functools", "heapq", "itertools", "math", "operator", "statistics",
    "typing", "scheduler_interface",
}


BLOCKED_NAMES = {
    "open", "input", "exec", "eval", "compile", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "dir", "breakpoint", "help", "exit", "quit",
}


class PolicyError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def immutable_literal(node):
    def immutable(value):
        return (type(value) in (int, float, complex, bool, str, bytes, type(None))
                or type(value) is tuple and all(immutable(item) for item in value))

    try:
        return immutable(ast.literal_eval(node))
    except (ValueError, TypeError, SyntaxError):
        return False


def check_source(source, filename="<policy>"):
    try:
        tree = ast.parse(source, filename=filename)
        code = compile(tree, filename, "exec")
    except SyntaxError as exc:
        raise PolicyError("SYNTAX_ERROR", str(exc)) from exc

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and immutable_literal(node.value):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if all(isinstance(target, ast.Name) for target in targets):
                continue
        raise PolicyError("INTERFACE_ERROR", "Use only imports, functions, and immutable literal constants at module level.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
            if node.level or any(alias.name == "*" or alias.name.startswith("_") for alias in node.names):
                raise PolicyError("INTERFACE_ERROR", "Relative, wildcard, and private imports are not allowed.")
        else:
            modules = []
        if any(module not in ALLOWED_IMPORTS for module in modules):
            raise PolicyError("INTERFACE_ERROR", f"Import not allowed: {', '.join(modules)}")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise PolicyError("INTERFACE_ERROR", "Global and nonlocal state are not allowed.")
        if isinstance(node, ast.Name) and (node.id in BLOCKED_NAMES or node.id.startswith("__")):
            raise PolicyError("INTERFACE_ERROR", f"Name not allowed: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or isinstance(node.ctx, (ast.Store, ast.Del))):
            raise PolicyError("INTERFACE_ERROR", "Private runtime attributes and attribute mutation are not allowed.")
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise PolicyError("INTERFACE_ERROR", "Function decorators are not allowed.")
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            defaults = node.args.defaults + [value for value in node.args.kw_defaults if value is not None]
            if not all(immutable_literal(value) for value in defaults):
                raise PolicyError("INTERFACE_ERROR", "Function defaults must be immutable literals.")
    return code


def validate_initial_state(initial, window_end):
    try:
        start, nodes, running = initial["current_time"], initial["nodes"], initial["running_jobs"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Initial state needs current_time, nodes, and running_jobs.") from exc
    if type(start) is not int or type(window_end) is not int or start >= window_end:
        raise ValueError("Invalid simulation window.")
    if type(nodes) is not list or not nodes or type(running) is not list:
        raise ValueError("Initial nodes and running jobs must be lists; nodes cannot be empty.")
    capacities = {}
    for node in nodes:
        try:
            node_id, cpu, memory = node["node_id"], node["cpus"], node["memory_mb"]
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid initial node record.") from exc
        if type(node_id) is not str or not node_id or node_id in capacities:
            raise ValueError("Node IDs must be unique nonempty strings.")
        if any(type(value) is not int or value <= 0 for value in (cpu, memory)):
            raise ValueError("Node capacities must be positive integers.")
        capacities[node_id] = cpu
    seen = set()
    used_cpu = dict.fromkeys(capacities, 0)
    # Historical RAM overbooking is preserved; new assignments are checked separately.
    for job in running:
        try:
            job_id, node_id = job["job_id"], job["node_id"]
            cpu, memory, remaining = job["alloccpus"], job["allocmem"], job["remaining_seconds"]
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid initial reservation.") from exc
        if type(job_id) is not int or job_id in seen:
            raise ValueError("Initial job IDs must be unique integers.")
        if type(node_id) is not str or node_id not in capacities:
            raise ValueError(f"Unknown initial node for job {job_id}.")
        if any(type(value) is not int or value <= 0 for value in (cpu, memory, remaining)):
            raise ValueError(f"Invalid resources or remaining duration for job {job_id}.")
        seen.add(job_id)
        used_cpu[node_id] += cpu
        if used_cpu[node_id] > capacities[node_id]:
            raise ValueError(f"Initial CPU reservations exceed capacity on {node_id}.")


def checked_jobs(records, nodes, window_start, window_end):
    if type(window_end) is not int or (window_start is not None and
            (type(window_start) is not int or window_start >= window_end)):
        raise ValueError("Invalid arrival window.")
    node_types = {(node.cpus, node.memory_mb) for node in nodes.values()}
    seen = set()
    previous = None
    for job, elapsed in records:
        values = (job.job_id, job.eligible, job.alloccpus, job.allocmem, job.timelimit, elapsed)
        if any(type(value) is not int for value in values):
            raise ValueError("Workload fields must be integers.")
        if min(job.alloccpus, job.allocmem, job.timelimit, elapsed) <= 0:
            raise ValueError(f"Nonpositive resource request or duration for job {job.job_id}")
        if not any(job.alloccpus <= c and job.allocmem <= m for c, m in node_types):
            raise ValueError(f"Job {job.job_id} does not fit any node.")
        if job.eligible >= window_end or (window_start is not None and job.eligible < window_start):
            raise ValueError(f"Job {job.job_id} is outside the arrival window.")
        if job.job_id in seen:
            raise ValueError(f"Duplicate workload ID: {job.job_id}")
        key = (job.eligible, job.job_id)
        if previous is not None and key < previous:
            raise ValueError("Workload must be sorted by (eligible, jobid).")
        seen.add(job.job_id)
        previous = key
        yield job, elapsed


def validate_selection(selected, waiting, nodes):
    if type(selected) is not list or any(
        type(item) is not tuple or len(item) != 2 or
        type(item[0]) is not int or type(item[1]) is not str for item in selected
    ):
        raise PolicyError("INTERFACE_ERROR", "schedule must return a list of (integer job ID, string node ID) tuples.")
    seen = set()
    used = {}
    for job_id, node_id in selected:
        if job_id in seen:
            raise PolicyError("INVALID_ACTION", f"Duplicate selected job {job_id}.")
        if job_id not in waiting:
            raise PolicyError("INVALID_ACTION", f"Job {job_id} is not waiting.")
        if node_id not in nodes:
            raise PolicyError("INVALID_ACTION", f"Unknown node {node_id}.")
        seen.add(job_id)
        usage = used.setdefault(node_id, [0, 0])
        usage[0] += waiting[job_id].alloccpus
        usage[1] += waiting[job_id].allocmem
        node = nodes[node_id]
        if usage[0] > node.free_cpus or usage[1] > node.free_memory_mb:
            raise PolicyError("INVALID_ACTION", f"The selected batch exceeds free resources on {node_id}.")
