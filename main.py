
from __future__ import annotations

from fastmcp import FastMCP

# Create MCP Server
mcp = FastMCP("arith")


# Convert input into number
def _as_number(x):
    # Accept integers and floats
    if isinstance(x, (int, float)):
        return float(x)

    # Accept numeric strings
    if isinstance(x, str):
        return float(x.strip())

    raise TypeError("Expected a number (int/float or numeric string)")


# 1. Addition
@mcp.tool()
async def add(a: float, b: float) -> float:
    """Return a + b."""
    return _as_number(a) + _as_number(b)


# 2. Subtraction
@mcp.tool()
async def subtract(a: float, b: float) -> float:
    """Return a - b."""
    return _as_number(a) - _as_number(b)


# 3. Multiplication
@mcp.tool()
async def multiply(a: float, b: float) -> float:
    """Return a * b."""
    return _as_number(a) * _as_number(b)


# 4. Division
@mcp.tool()
async def divide(a: float, b: float) -> float:
    """Return a / b. Raises an error on division by zero."""

    a = _as_number(a)
    b = _as_number(b)

    if b == 0:
        raise ZeroDivisionError("Division by zero")

    return a / b


# 5. Power
@mcp.tool()
async def power(a: float, b: float) -> float:
    """Return a ** b."""
    return _as_number(a) ** _as_number(b)


# 6. Modulus
@mcp.tool()
async def modulus(a: float, b: float) -> float:
    """Return a % b. Raises an error on modulus by zero."""

    a = _as_number(a)
    b = _as_number(b)

    if b == 0:
        raise ZeroDivisionError("Modulus by zero")

    return a % b


# Run MCP Server
if __name__ == "__main__":
    mcp.run()
