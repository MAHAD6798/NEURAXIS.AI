import re
import os

with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

with open('new_css.txt', 'r', encoding='utf-8') as f:
    new_css = f.read()

# Define the pattern to replace (from the start of the CSS to the end of the markdown block)
pattern = re.compile(r'st\.markdown\("""\n<style>.*?</style>\n\n<!-- 3D background scene: Three\.js Container -->\n<div id="threejs-container" style="position:fixed; top:0; left:0; width:100vw; height:100vh; z-index:0; pointer-events:none;"></div>\n""", unsafe_allow_html=True\)', re.DOTALL)

# Check if the pattern matches
if pattern.search(content):
    new_content = pattern.sub(new_css, content)
    with open('app.py', 'w', encoding='utf-8') as f:
        f.write(new_content)
    print("CSS successfully replaced in app.py")
else:
    print("Pattern not found in app.py")
