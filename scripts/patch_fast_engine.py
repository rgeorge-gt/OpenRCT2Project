"""Apply only a local headless scheduler patch to the pinned v0.5.6 source.

Normal engine Tick() executes every game update. No gameplay or calendar writes.
The patch is activated only for a headless process with a per-run marker file.
"""
from pathlib import Path
import sys

MARK='// DSAN6650 headless fast scheduling'
ANCHOR='''            _uiContext->ProcessMessages();
            if (_ticksAccumulator < kGameUpdateTimeMS)'''
BLOCK='''            _uiContext->ProcessMessages();
            // DSAN6650 headless fast scheduling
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
                        for (int batch = 0; batch < 32 && GameIsNotPaused() && !_finished; ++batch)
                        {
                            Tick();
                        }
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
    if MARK in source:return source
    if source.count(ANCHOR)!=1 or source.count('#include <chrono>')!=1:
        raise ValueError('Source layout differs from reviewed OpenRCT2 v0.5.6; refusing to patch')
    return source.replace('#include <chrono>','#include <chrono>\n#include <cstdlib>\n#include <cstdio>',1).replace(ANCHOR,BLOCK,1)

if __name__=='__main__':
    p=Path(sys.argv[1])/'src/openrct2/Context.cpp'
    p.write_text(patch(p.read_text()))
    print('Local headless scheduler patch installed:',p)
