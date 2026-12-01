@echo off
rem Compile FLIP Fluids 1.8.9 (sources : third_party\Blender-FLIP-Fluids, commit 838988e) avec MSVC + Ninja, sans Alembic.
rem Puis zipper build\bl_flip_fluids\flip_fluids_addon (voir README).
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0..\third_party\Blender-FLIP-Fluids"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DWITH_ALEMBIC=OFF || exit /b 2
cmake --build build || exit /b 3
