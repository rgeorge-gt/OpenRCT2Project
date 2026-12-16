"""Apply only a local headless scheduler patch to the pinned v0.5.6 source.

Normal engine Tick() executes every game update. No gameplay or calendar writes.
The patch is activated only for a headless process with a per-run marker file.
"""
from pathlib import Path
import sys
import re

MARK='// DSAN6650 v080 headless scheduler 1000 Hz'
ANCHOR='''            _uiContext->ProcessMessages();
            if (_ticksAccumulator < kGameUpdateTimeMS)'''
BLOCK='''            _uiContext->ProcessMessages();
            // DSAN6650 v080 headless scheduler 1000 Hz
            // A local, paused/stepped RL session opts in using a marker file.
            // Run existing Tick() rather than advancing the calendar directly.
            if (gOpenRCT2Headless && GameIsNotPaused())
            {
                const char* marker = std::getenv("OPENRCT2_RL_FAST_MARKER");
                if (marker != nullptr)
                {
                    if (auto* file = std::fopen(marker, "r"))
                    {
                        std::fclose(file);
                        // Return to the outer loop frequently for network polling.
                        const auto start = std::chrono::steady_clock::now();
                        int processed = 0;
                        for (; processed < 16 && GameIsNotPaused() && !_finished; ++processed)
                        {
                            Tick();
                        }
                        // Target 1,000 original Tick() calls/s at native speed 1.
                        // No catch-up or skipping when the CPU is slower.
                        std::this_thread::sleep_until(start + std::chrono::milliseconds(processed));
                        _ticksAccumulator = 0.0f;
                        _backgroundWorker.dispatchCompleted();
                        ContextHandleInput();
                        WindowUpdateAll();
                        return;
                    }
                }
            }
            if (_ticksAccumulator < kGameUpdateTimeMS)'''

def patch(source):
    # The old exact substring rejected equivalent formatting. Scope the
    # insertion to RunFixedFrame and require the original update loop.
    if MARK in source:
        if source.count(MARK) != 1:
            raise ValueError('Multiple scheduler markers; refusing to patch')
        return source
    if '// DSAN6650 headless fast scheduling' in source:
        raise ValueError('Older scheduler detected; use a fresh v0.5.6 checkout')
    start = list(re.finditer(r"\bvoid\s+RunFixedFrame\s*\(\s*float\s+deltaTime\s*\)\s*\{", source))
    end = list(re.finditer(r"\bvoid\s+RunVariableFrame\s*\(", source))
    if len(start) != 1 or len(end) != 1 or start[0].end() >= end[0].start():
        raise ValueError('Expected one RunFixedFrame and following RunVariableFrame; inspect Context.cpp')
    lo, hi = start[0].end(), end[0].start()
    body = source[lo:hi]
    anchors = list(re.finditer(r"(?m)^[ \t]*if\s*\(\s*_ticksAccumulator\s*<\s*kGameUpdateTimeMS\s*\)", body))
    # Verify both the ordinary native tick and the accumulator update.
    loop = re.search(r"while\s*\(\s*_ticksAccumulator\s*>=\s*kGameUpdateTimeMS\s*\)\s*\{\s*Tick\s*\(\s*\)\s*;\s*_ticksAccumulator\s*-=\s*kGameUpdateTimeMS\s*;", body)
    messages = re.search(r"_uiContext\s*->\s*ProcessMessages\s*\(\s*\)\s*;", body)
    if len(anchors) != 1 or not loop or not messages or not (messages.end() <= anchors[0].start() < loop.start()):
        raise ValueError('Native RunFixedFrame differs structurally: sleep anchors=%d, tick loop=%s, message pump=%s. No file changed.\n%s' % (len(anchors), bool(loop), bool(messages), body[:2400]))
    # Keep original ProcessMessages and the original if/while blocks intact.
    insertion = BLOCK.split('\n', 1)[1].rsplit('\n', 1)[0] + '\n'
    pos = lo + anchors[0].start()
    patched = source[:pos] + insertion + source[pos:]
    # Include the scheduler's direct dependencies if not already included.
    includes = ['chrono', 'cstdlib', 'cstdio', 'thread']
    missing = [h for h in includes if not re.search(r'(?m)^\s*#\s*include\s*<'+h+r'>', patched)]
    if missing:
        matches = list(re.finditer(r'(?m)^\s*#\s*include\s*"Context\.h"[^\n]*$', patched))
        if len(matches) != 1:
            raise ValueError('Expected one Context.h include; no file changed')
        pos = matches[0].end()
        patched = patched[:pos] + ''.join('\n#include <'+h+'>' for h in missing) + patched[pos:]
    return patched

if __name__=='__main__':
    p=Path(sys.argv[1])/'src/openrct2/Context.cpp'
    p.write_text(patch(p.read_text()))
    print('Local headless scheduler patch installed:',p)
