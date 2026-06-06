import re
import os

filepath = 'website/index.html'
with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Remove Sections 5, 6, 7, 8
# The comment <!-- SECTION 5: PREMIUM SLIDING TESTIMONIALS --> marks the start
# The end is the closing </section> before </main>
import re
start_marker = "<!-- SECTION 5: PREMIUM SLIDING TESTIMONIALS -->"
end_marker = "</main>"

start_idx = content.find(start_marker)
end_idx = content.find(end_marker)

if start_idx != -1 and end_idx != -1:
    content = content[:start_idx] + content[end_idx:]

# 2. Update Nav links (Desktop)
desktop_nav_old = """                <a href="#portfolio" class="nav-link" id="nav-lnk-portfolio">Phases</a>
                <a href="#testimonials" class="nav-link" id="nav-lnk-testimonials">Reviews</a>
                <a href="#pricing" class="nav-link" id="nav-lnk-pricing">Pricing</a>
                <a href="#faq" class="nav-link" id="nav-lnk-faq">FAQ</a>
                <a href="#contact" class="nav-link" id="nav-lnk-contact">Contact</a>"""
desktop_nav_new = """                <a href="#portfolio" class="nav-link" id="nav-lnk-portfolio">Phases</a>"""
content = content.replace(desktop_nav_old, desktop_nav_new)

# 3. Update Nav links (Mobile)
mobile_nav_old = """            <a href="#portfolio" class="mobile-nav-link" id="mob-lnk-portfolio">Phases</a>
            <a href="#testimonials" class="mobile-nav-link" id="mob-lnk-testimonials">Reviews</a>
            <a href="#pricing" class="mobile-nav-link" id="mob-lnk-pricing">Pricing</a>
            <a href="#faq" class="mobile-nav-link" id="mob-lnk-faq">FAQ</a>
            <a href="#contact" class="mobile-nav-link" id="mob-lnk-contact">Contact</a>"""
mobile_nav_new = """            <a href="#portfolio" class="mobile-nav-link" id="mob-lnk-portfolio">Phases</a>"""
content = content.replace(mobile_nav_old, mobile_nav_new)

# 4. Update CTA Nav buttons
cta_nav_old = """<a href="#contact" class="cta-nav-btn magnetic-btn" id="btn-nav-cta">Launch Engine</a>"""
cta_nav_new = """<a href="http://localhost:8501" target="_blank" class="cta-nav-btn magnetic-btn" id="btn-nav-cta">Launch Project</a>"""
content = content.replace(cta_nav_old, cta_nav_new)

mob_cta_old = """<a href="#contact" class="cta-nav-btn text-center" id="mob-btn-cta">Launch Engine</a>"""
mob_cta_new = """<a href="http://localhost:8501" target="_blank" class="cta-nav-btn text-center" id="mob-btn-cta">Launch Project</a>"""
content = content.replace(mob_cta_old, mob_cta_new)

# 5. Update Hero Secondary
hero_sec_old = """<a href="#contact" class="btn-secondary magnetic-btn" id="btn-hero-secondary">
                            <span>Request Demo</span>
                        </a>"""
hero_sec_new = """<a href="http://localhost:8501" target="_blank" class="btn-secondary magnetic-btn" id="btn-hero-secondary">
                            <span>Open Streamlit App</span>
                        </a>"""
content = content.replace(hero_sec_old, hero_sec_new)

# 6. Also update Footer links
footer_links_old = """                <a href="#features" class="footer-link">Constraint Solvers</a>
                <a href="#portfolio" class="footer-link">Phases 1 - 6</a>
                <a href="#pricing" class="footer-link">Access Plans</a>"""
footer_links_new = """                <a href="#features" class="footer-link">Constraint Solvers</a>
                <a href="#portfolio" class="footer-link">Phases 1 - 6</a>"""
content = content.replace(footer_links_old, footer_links_new)

# 7. Add "Launch Phase Workspace" to every panel in Portfolio
# We can find each <div class="panel-specs"> block and append the button after it.
for phase_num in range(1, 7):
    # This regex looks for panel-specs block and inserts the button right after it.
    
    # Actually, simpler way: find the panel-specs ending div.
    pattern = re.compile(rf'(<!-- Panel Phase {phase_num} -->.*?<div class="panel-specs">.*?</div>\s*</div>)', re.DOTALL)
    
    def replacer(match):
        return match.group(1) + f'\n                                <a href="http://localhost:8501" target="_blank" class="btn-primary magnetic-btn" style="margin-top: 1.5rem; display: inline-flex; font-size: 0.85rem; padding: 0.6rem 1.2rem;">\n                                    <span>Run Phase {phase_num} Project Workspace</span>\n                                </a>'
    
    content = pattern.sub(replacer, content)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print("HTML transformations completed.")
