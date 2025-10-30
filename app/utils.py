from typing import List

def simple_split(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    chunks, start = [], 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        cut = text.rfind(" ", start, end)
        if cut == -1 or cut <= start + size // 2:
            cut = end
        chunks.append(text[start:cut].strip())
        if cut >= n:
            break
        start = max(0, cut - overlap)
    return [c for c in chunks if c]