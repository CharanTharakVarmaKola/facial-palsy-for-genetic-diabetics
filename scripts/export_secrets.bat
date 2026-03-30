@echo off
echo Exporting .env to GitHub Secrets...
echo.
echo IMPORTANT: You need 'gh' CLI installed and authenticated.
echo Install from: https://cli.github.com/
echo.

for /f "tokens=1,* delims==" %%a in (.env) do (
    echo Setting secret: %%a
    gh secret set %%a --body "%%b"
)

echo.
echo Secrets exported! Verify at:
echo https://github.com/CharanTharakVarmaKola/facial-palsy-for-genetic-diabetics/settings/secrets/actions
