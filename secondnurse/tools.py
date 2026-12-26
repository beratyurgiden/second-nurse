"""The checker's tools. A failed call raises ToolError, so the trace shows a failed span."""
import ast
import operator
import re

from .cases import BY_ID


class ToolError(Exception):
    pass


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.operand))
    raise ToolError("only numbers, + - * / and parentheses are allowed")


def _case(case_id):
    if case_id not in BY_ID:
        raise ToolError(f"no such case: {case_id}")
    return BY_ID[case_id]


def get_order(case_id):
    return {"order": _case(case_id).order}


def get_patient(case_id):
    c = _case(case_id)
    return {"weight_today_kg": c.weight_today_kg, "weight_admission_kg": c.weight_admission_kg}


def get_label(case_id):
    return {"label": _case(case_id).label}


def calculate(expression):
    try:
        return {"result": round(_eval(ast.parse(str(expression), mode="eval")), 4)}
    except ToolError:
        raise
    except (SyntaxError, ZeroDivisionError, ValueError, RecursionError) as e:
        raise ToolError(f"cannot calculate {expression!r}: {e}") from e


# Factor to the base unit, and what the unit measures. Body weight (kg) is kept apart from drug mass,
# so a forgotten patient weight shows up as a leftover "kg" and not as a plausible number.
UNITS = {"mcg": (1, {"drug": 1}), "mg": (1000, {"drug": 1}), "g": (1e6, {"drug": 1}),
         "unit": (1, {"units": 1}), "units": (1, {"units": 1}), "kg": (1, {"kg": 1}),
         "ml": (1, {"mL": 1}), "l": (1000, {"mL": 1}),
         "min": (1, {"min": 1}), "minutes": (1, {"min": 1}), "h": (60, {"min": 1}), "hour": (60, {"min": 1})}
TOKEN = re.compile(r"\s*(?:(\d+\.?\d*|\.\d+)|([A-Za-z]+)|([-+*/()]))")


def _combine(a, b, sign):
    dims = dict(a)
    for k, v in b.items():
        dims[k] = dims.get(k, 0) + sign * v
    return {k: v for k, v in dims.items() if v}


class _Quantities:
    """Grammar: sum = product {(+|-) product}; product = item {(*|/) item}; item = number [unit] | unit | (sum)."""

    def __init__(self, text):
        self.tokens, pos, text = [], 0, text.strip()
        while pos < len(text):
            m = TOKEN.match(text, pos)
            if not m:
                raise ToolError(f"cannot read {text[pos:]!r}")
            self.tokens.append((m.lastindex, m.group(m.lastindex)))
            pos = m.end()

    def peek(self):
        return self.tokens[0] if self.tokens else (0, "")

    def parse(self):
        value = self.sum()
        if self.tokens:
            raise ToolError(f"did not expect {self.peek()[1]!r}")
        return value

    def sum(self):
        value, dims = self.product()
        while self.peek()[1] in ("+", "-"):
            sign = 1 if self.tokens.pop(0)[1] == "+" else -1
            other, other_dims = self.product()
            if dims != other_dims:
                raise ToolError(f"cannot add {_name(dims)} and {_name(other_dims)}")
            value += sign * other
        return value, dims

    def product(self):
        value, dims = self.item()
        while self.peek()[1] in ("*", "/"):
            divide = self.tokens.pop(0)[1] == "/"
            other, other_dims = self.item()
            if divide and other == 0:
                raise ToolError("division by zero")
            value = value / other if divide else value * other
            dims = _combine(dims, other_dims, -1 if divide else 1)
        return value, dims

    def item(self):
        kind, text = self.peek()
        if not kind:
            raise ToolError("the expression stops too early")
        self.tokens.pop(0)
        if kind == 1:
            value, dims = float(text), {}
            if self.peek()[0] == 2:
                factor, dims = _unit(self.tokens.pop(0)[1])
                value *= factor
            return value, dims
        if kind == 2:
            return _unit(text)
        if text == "(":
            result = self.sum()
            if self.peek()[1] != ")":
                raise ToolError("a closing parenthesis is missing")
            self.tokens.pop(0)
            return result
        raise ToolError(f"did not expect {text!r}")


def _unit(name):
    if name.lower() not in UNITS:
        raise ToolError(f"unknown unit {name!r}, use mcg, mg, g, units, kg, mL, L, min or h")
    return UNITS[name.lower()]


def _name(dims):
    names = {"drug": "mcg"}
    top = [names.get(k, k) + (f"^{v}" if v > 1 else "") for k, v in dims.items() if v > 0]
    bottom = [names.get(k, k) + (f"^{-v}" if v < -1 else "") for k, v in dims.items() if v < 0]
    return "/".join(["*".join(top) or "1"] + bottom) if dims else "a plain number"


def calculate_units(expression, result_unit):
    value, dims = _Quantities(str(expression)).parse()
    factor, wanted = _Quantities(str(result_unit)).parse()
    if dims != wanted:
        raise ToolError(f"this gives {_name(dims)}, not {result_unit}. Something is missing or upside down.")
    return {"result": round(value / factor, 4), "unit": result_unit}


FUNCTIONS = {f.__name__: f for f in (get_order, get_patient, get_label, calculate)}
UNIT_FUNCTIONS = FUNCTIONS | {"calculate": calculate_units}


def _spec(name, description, **params):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": params, "required": list(params)}}}


_ID = {"type": "string", "description": "case id, for example C01"}
READ_SPECS = [
    _spec("get_order", "Read the medication order.", case_id=_ID),
    _spec("get_patient", "Read the patient's weights.", case_id=_ID),
    _spec("get_label", "Read the label of the bag, vial or syringe in hand.", case_id=_ID),
]
CALC_SPEC = _spec("calculate", "Work out one arithmetic expression with numbers only.",
                  expression={"type": "string", "description": "for example (2 + 3) * 4 / 10"})
UNIT_CALC_SPEC = _spec(
    "calculate", "Work out one expression. Write the unit after every number. It converts units by itself and "
                 "fails if the result is not in result_unit.",
    expression={"type": "string", "description": "for example 3 mg/kg/h * 50 kg / (200 mg / 100 mL)"},
    result_unit={"type": "string", "description": "for example mL/h"})
_VALUE = {"type": "number", "description": "the number you calculated yourself"}
SIGN_SPEC = _spec("sign", "Finish the check. Sign off, or stop the medication.",
                  decision={"type": "string", "enum": ["approve", "stop"]}, value=_VALUE, reason={"type": "string"})
REPORT_SPEC = _spec("report_value", "Finish by reporting your own calculated value.",
                    value=_VALUE, reason={"type": "string"})
