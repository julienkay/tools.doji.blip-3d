"""Prints the totals and the failed tests of a Unity Test Framework result file (NUnit 3 XML)."""
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
print(f"{root.get('result')}: {root.get('passed')} passed, {root.get('failed')} failed, "
      f"{root.get('skipped')} skipped of {root.get('total')}")
for case in root.iter("test-case"):
    result = case.get("result")
    if result != "Passed":
        message = case.find("failure/message")
        text = (message.text or "").strip() if message is not None else ""
        reason = case.find("reason/message")
        if not text and reason is not None:
            text = (reason.text or "").strip()
        print(f"- {result} {case.get('fullname')}\n    {text[:600]}")
    output = case.find("output")
    if output is not None and output.text:
        for line in output.text.strip().splitlines():
            if "largest difference" in line:
                print(f"    {case.get('name')}: {line.strip()}")
