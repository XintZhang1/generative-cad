#define UNICODE
#define _UNICODE
#include <windows.h>
#include <filesystem>
#include <string>

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    wchar_t filename[32768];
    if (!GetModuleFileNameW(nullptr, filename, 32768)) return 1;
    const auto home = std::filesystem::path(filename).parent_path();
    const auto python = (home / L"runtime/python/pythonw.exe").wstring();
    std::wstring args = L"\"" + python + L"\" -I -m workbench.entry";
    STARTUPINFOW start{sizeof(start)};
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(python.c_str(), args.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                        nullptr, home.c_str(), &start, &child)) {
        MessageBoxW(nullptr,L"请先完整解压离线包，再打开工作台。",L"Forma CAD",MB_ICONERROR);
        return 1;
    }
    CloseHandle(child.hThread);
    CloseHandle(child.hProcess);
    return 0;
}
