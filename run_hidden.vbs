Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "D:\crypto-lab"
WshShell.Run "cmd.exe /c ""D:\crypto-lab\watchdog.bat""", 0, False
