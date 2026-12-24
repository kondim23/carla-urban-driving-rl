# Example: copy this file to local_env.ps1 and write your own folders. Git ignores the copy.
# Settings for running the project on Windows. They apply only to the current PowerShell window.
# Use:  . .\local_env.ps1

$env:CARLA_ROOT = "C:\path\to\CARLA_0.9.16"
$tools = "C:\path\to\tools"  # holds the virtual environment "venv" and the temporary files

# Keep temporary files (also those of Ray) in the same place
New-Item -ItemType Directory -Force "$tools\tmp" | Out-Null
$env:TEMP = "$tools\tmp"
$env:TMP = "$tools\tmp"

& "$tools\venv\Scripts\Activate.ps1"
