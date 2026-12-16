"""Options of the body motion steps.

Each step defines one argparse parser. The same parser serves the command line (`main(argv)`) and calls from Python
(`run(**options)`, keyword names = the parser's destinations), so both read the same defaults and give the same values.
"""
import argparse


def _takes_values(action):
    return action.nargs != 0 and not isinstance(action, (argparse._StoreConstAction, argparse._CountAction))


def _is_list(action):
    return action.nargs in ("+", "*") or isinstance(action.nargs, int) and action.nargs > 1


def _one(action, value):
    """one given value as the command line would read it: through the option's type, from its text when it is not text."""
    if action.type is None:
        return value if isinstance(value, str) else str(value)
    return action.type(value if isinstance(value, str) else str(value))


def _given(action, value):
    if value is None or not _takes_values(action):
        return value
    if _is_list(action) or isinstance(action, argparse._AppendAction):
        items = list(value) if isinstance(value, (list, tuple)) else [value]
        return [_one(action, v) for v in items]
    return _one(action, value)


def _default(action):
    """the default as parse_args leaves it: a text default goes through the option's type, any other stays as it is."""
    value = action.default
    if isinstance(value, str) and action.type is not None:
        return action.type(value)
    return value


def namespace(parser, options):
    """the parse_args result of the parser with `options` given (keyword name = destination); an unknown name, a missing
    required option, a value outside an option's choices or a list of the wrong length raises TypeError / ValueError."""
    actions = {}
    for a in parser._actions:
        if a.dest != "help":
            actions.setdefault(a.dest, []).append(a)
    unknown = sorted(set(options) - set(actions))
    if unknown:
        raise TypeError(f"unknown options: {', '.join(unknown)}")
    values = {}
    for dest, group in actions.items():
        if dest not in options:
            values[dest] = _default(group[0])
            continue
        action = next((a for a in group if _takes_values(a)), group[0])
        value = _given(action, options[dest])
        if isinstance(action.nargs, int) and action.nargs > 1 and value is not None and len(value) != action.nargs:
            raise ValueError(f"option {dest}: {action.nargs} values expected, {len(value)} given")
        if action.nargs == "+" and value is not None and not value:
            raise ValueError(f"option {dest}: at least one value expected")
        if action.choices is not None and value is not None:
            for v in value if isinstance(value, list) else [value]:
                if v not in action.choices:
                    raise ValueError(f"option {dest}: {v!r} is not one of {list(action.choices)}")
        values[dest] = value
    for dest, value in parser._defaults.items():
        values.setdefault(dest, value)
    missing = [d for d, group in actions.items() if any(a.required for a in group) and d not in options]
    if missing:
        raise TypeError(f"missing options: {', '.join(missing)}")
    return argparse.Namespace(**values)
