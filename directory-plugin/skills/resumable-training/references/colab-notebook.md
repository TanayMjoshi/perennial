# Colab notebook, cell by cell

Trains with all state on Google Drive, so a disconnect costs seconds.

**Before you start**
1. Runtime, Change runtime type, choose a GPU.
2. Set `PROJECT` and `RUN` in cell 1.
3. Run the cells from top to bottom. The cell with the long run is the second last one.

**If Colab disconnects:** run all cells again, unchanged. A finished run is
skipped (`[skip]`), an interrupted one continues from its last checkpoint
(`[resume] continuing from ...`).

**Drive space.** Every checkpoint replaces the previous one. Google Drive may keep
the replaced files in its bin, and the bin counts towards your storage. If Drive
reports that it is full, empty the bin in Google Drive on the web.

Build the notebook from the cells below, in this order. Each code block is one cell.

## Cell 1: mount Drive

```python
# Cell 1: mount Drive. All state lives there, so it outlives the Colab machine.
import os
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
PROJECT, RUN = 'my_project', 'run_001'          # REPLACE
OUT = f'/content/drive/MyDrive/{PROJECT}/{RUN}'
os.makedirs(OUT, exist_ok=True)
print('state and results go to', OUT)
```

## Cell 2: GPU check and packages

```python
# Cell 2: GPU check and packages
import torch
print('CUDA:', torch.cuda.is_available(), '|',
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU: change the runtime type')
# add the packages of the job here
```

## Cells 3 to 5: the three files

Three cells, one per file. Each cell starts with a `%%writefile` line and is
followed by the complete code block of the reference file named in the table.

| Cell | First line of the cell | Then the code block of |
|---|---|---|
| 3 | `%%writefile /content/perennial.py` | `toolkit.md` |
| 4 | `%%writefile /content/crash_test.py` | `crash-test.md` |
| 5 | `%%writefile /content/train.py` | `train-template.md`, adapted to the job |

## Cell 6: crash test

The double braces are needed: the notebook turns them into the single braces
that the crash test expects.

```python
# Cell 6: crash test with small settings on the local disk (not on Drive).
# The job is killed before epoch 4, restarted, and compared with an uninterrupted
# run. Go on only if the last line says PASS.
!python /content/crash_test.py --crash-at 3 --work /content/crash_test -- python /content/train.py --epochs 6 --out {{out}}
```

## Cell 7: the long run

```python
# Cell 7: the long run. After a disconnect, run all cells again.
!python /content/train.py --out "{OUT}" --save-every-minutes 10
```

## Cell 8: flush Drive

```python
# Cell 8: make sure the last files have reached Drive.
import os
print(sorted(os.listdir(OUT)))
drive.flush_and_unmount()
```
