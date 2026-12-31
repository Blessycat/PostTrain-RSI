"""The legacy command shares the same implementation as python -m posttrain_rsi."""
from posttrain_rsi.cli import dispatch, main, parser

if __name__ == "__main__":
    raise SystemExit(main())
