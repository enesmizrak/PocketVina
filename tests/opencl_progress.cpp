// Exercise both animation and redirected output without a GPU or a terminal.
#include "../pocketvina/lib/opencl_progress.h"

#include <cassert>
#include <new>
#include <string>
#include <unistd.h>
#include <type_traits>

using opencl_host::Progress;

static_assert(!std::is_copy_constructible<Progress>::value);
static_assert(!std::is_move_constructible<Progress>::value);

int main() {
    // Capture the same stream the CLI uses, including its carriage returns.
    auto* output = std::tmpfile();
    assert(output);
    assert(dup2(fileno(output), fileno(stdout)) != -1);
    {
        Progress quiet(false, true);
        quiet.finish();
    }
    {
        Progress quiet(false, false);
    }
    for (bool terminal : {false, true}) {
        for (int i = 0; i < 16; ++i) {
            {
                Progress success(true, terminal);
                success.finish();
                success.finish();
            }
            try {
                Progress failure(true, terminal);
                throw std::bad_alloc();
            } catch (const std::bad_alloc&) {
                continue;
            }
            assert(false);
        }
    }
    std::fflush(stdout);
    std::rewind(output);
    std::string text;
    for (int ch; (ch = std::fgetc(output)) != EOF; ) text += static_cast<char>(ch);
    std::fclose(output);
    std::string expected;
    for (int i = 0; i < 32; ++i) {
        expected += "\n\rPerform docking|================done=================|\n";
        expected += "\n\rPerform docking|================error================|\n";
    }
    assert(text == expected);
}
