#!/usr/bin/env python
"""
Run Dashboard Script
====================
Start the web-based IDS monitoring dashboard.

Usage:
    python scripts/run_dashboard.py [--port 8050] [--debug]
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DashboardConfig
from src.dashboard import IDSDashboard
from src.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description='Run IDS Dashboard')
    parser.add_argument('--port', type=int, default=8050, help='Port number')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Host address')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()
    
    logger = setup_logging('dashboard')
    
    config = DashboardConfig(
        host=args.host,
        port=args.port,
        debug=args.debug
    )
    
    print("=" * 60)
    print("IDS MONITORING DASHBOARD")
    print("=" * 60)
    print(f"Starting server at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop")
    print("=" * 60)
    
    dashboard = IDSDashboard(config)
    dashboard.run()


if __name__ == "__main__":
    main()
