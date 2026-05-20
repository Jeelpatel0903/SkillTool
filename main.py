#!/usr/bin/env python3
"""
Codebase RAG Engine

Usage:
    python main.py ingest --repo ./my-project --repo-id my-proj
    python main.py query "how does authentication work" --repo-id my-proj
    python main.py server --port 8000
    python main.py knowledge --repo-id my-proj --repo-path ./my-project
    python main.py status
    python main.py mcp-cmd --config config.yaml
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from interface.cli import app

if __name__ == "__main__":
    app()
