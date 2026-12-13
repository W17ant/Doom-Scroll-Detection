APP  = DoomScrollMenu
REPO = $(abspath $(CURDIR)/..)

$(APP).app: $(APP).swift Info.plist Makefile
	@mkdir -p $(APP).app/Contents/MacOS
	@cp Info.plist $(APP).app/Contents/
	@# The app runs the detector from this checkout: rebuild if you move it.
	@plutil -replace RepoPath -string "$(REPO)" $(APP).app/Contents/Info.plist
	swiftc -O -swift-version 5 -o $(APP).app/Contents/MacOS/$(APP) $(APP).swift
	@# Sign the whole bundle so macOS reads the camera usage text.
	codesign --force --sign - $(APP).app
	@touch $(APP).app

run: $(APP).app
	@open $(APP).app

test: $(APP).app
	../venv/bin/python engine.py --selftest
	$(APP).app/Contents/MacOS/$(APP) --selftest

clean:
	@rm -rf $(APP).app

.PHONY: run test clean
