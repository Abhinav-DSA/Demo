"""
Guarantees the project root is on sys.path so `from config import settings`,
`from parsers.pdf_parser import ...`, etc. resolve regardless of the
directory pytest is invoked from.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
