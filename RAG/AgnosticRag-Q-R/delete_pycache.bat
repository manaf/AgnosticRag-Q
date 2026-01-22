@echo off
echo Deleting __pycache__ folders...

for /d /r %%D in (__pycache__) do (
    if exist "%%D" (
        echo Deleting: %%D
        rmdir /s /q "%%D"
    )
)

echo Done.
pause
