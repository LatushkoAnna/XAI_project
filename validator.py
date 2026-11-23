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


def checked_jobs(records, cpus, memory_mb, window_start, window_end):
    if any(type(value) is not int for value in (cpus, memory_mb, window_start, window_end)):
        raise ValueError("Capacities and window bounds must be integers.")
    if min(cpus, memory_mb) <= 0 or window_start >= window_end:
        raise ValueError("Capacities and window length must be positive.")
    seen = set()
    previous = None
    for job, elapsed in records:
        values = (job.job_id, job.eligible, job.alloccpus, job.allocmem, job.timelimit, elapsed)
        if any(type(value) is not int for value in values):
            raise ValueError("Workload fields must be integers.")
        if min(job.alloccpus, job.allocmem, job.timelimit, elapsed) <= 0:
            raise ValueError(f"Nonpositive resource request or duration for job {job.job_id}")
        if job.alloccpus > cpus or job.allocmem > memory_mb:
            raise ValueError(f"Job {job.job_id} does not fit the cluster.")
        if not window_start <= job.eligible < window_end:
            raise ValueError(f"Job {job.job_id} is outside the arrival window.")
        if job.job_id in seen:
            raise ValueError(f"Duplicate workload ID: {job.job_id}")
        key = (job.eligible, job.job_id)
        if previous is not None and key < previous:
            raise ValueError("Workload must be sorted by (eligible, jobid).")
        seen.add(job.job_id)
        previous = key
        yield job, elapsed


def validate_selection(selected, waiting, free_cpus, free_memory):
    if type(selected) is not list or any(type(job_id) is not int for job_id in selected):
        raise PolicyError("INTERFACE_ERROR", "schedule must return a list of integer IDs.")
    if len(set(selected)) != len(selected):
        raise PolicyError("INVALID_ACTION", "Duplicate selected IDs.")
    cpus = memory = 0
    for job_id in selected:
        if job_id not in waiting:
            raise PolicyError("INVALID_ACTION", f"Job {job_id} is not waiting.")
        cpus += waiting[job_id].alloccpus
        memory += waiting[job_id].allocmem
    if cpus > free_cpus or memory > free_memory:
        raise PolicyError("INVALID_ACTION", "The selected batch exceeds free resources.")
