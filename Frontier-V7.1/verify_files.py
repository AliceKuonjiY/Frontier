"""Independent byte-level integrity check of every file in the source distribution."""
from pathlib import Path
from hashlib import sha256
root=Path(__file__).resolve().parent
def verify():
    lines=(root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in lines:
        h,key=line.split('  ',1)
        p=(root/key).resolve(strict=True)
        if root not in p.parents or sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError('Changed or missing file: '+key)
    print('Verified',len(lines),'files.')
if __name__=='__main__':verify()
