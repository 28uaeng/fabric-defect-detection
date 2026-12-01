#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Run on server: python scripts/convert_on_server.py
# Reads zips from /root/autodl-tmp/tianchi_fabric
# Outputs to /root/autodl-tmp/fabric-defect-detection/data/tianchi_fabric

import sys
sys.path.insert(0, '.')
import scripts.convert_tianchi_to_yolo as conv

conv.ZIP_DIR = conv.Path('/root/autodl-tmp/tianchi_fabric')
conv.OUT_DIR = conv.Path('/root/autodl-tmp/fabric-defect-detection/data/tianchi_fabric')

conv.main()
