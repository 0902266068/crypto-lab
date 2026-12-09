Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "D:\crypto-lab"
WshShell.Run "cmd.exe /c """"D:\crypto-lab\.venv\Scripts\uvicorn.exe"" backend.main:app --host 127.0.0.1 --port 8000 >> D:\crypto-lab\data\server.log 2>&1""", 0, False
