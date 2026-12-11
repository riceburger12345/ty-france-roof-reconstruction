"""Read-only imports of the preserved reconstruction; new outputs stay separate."""
from pathlib import Path
import sys
TASK=Path(__file__).resolve().parents[3]
ROOT=TASK/'working/geometry_sensitivity'
MEASURED=TASK/'references/measured'
INTERPRET=TASK/'references/interpretations'
PROJECT=TASK/'references/camera'
sys.path.insert(0,str(MEASURED/'analysis'))
sys.path.insert(0,str(PROJECT/'src'))
import record_geometry as rg
rg.PROJECT=PROJECT
rg.DATA=PROJECT/'data/reconstruction'
BASE_INPUT=MEASURED/'results/inference_primary_extended'
BASE_RUN=MEASURED/'results/sampling_followup/runs/transport_extended_202610196.npz'
