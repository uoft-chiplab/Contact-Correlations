import os
import sys

# Analysis Scripts/
root = os.path.dirname(os.path.dirname(os.getcwd()))

# Fast-Modulation-Contact-Correlation-Project\analysis
analysis_folder = 'f:\\Analysis Scripts\\analysis'
if analysis_folder not in sys.path:
	sys.path.append(analysis_folder)
	
print(f"adding {analysis_folder} to sys.path")

proj_path = os.path.dirname(os.path.realpath(__file__))
root = os.path.dirname(proj_path)
# put this repo first so contact_correlations.* resolves here, not to the old
# copy in f:\Analysis Scripts\analysis\contact_correlations

print(f"adding {root} to sys.path")
if root not in sys.path:
	sys.path.insert(0, root)