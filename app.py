# app.py
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
import os
import base64
import time
import copy
import math
from utils.ml_models import (
    build_graph, AIAgent, breadth_first_search, depth_first_search,
    depth_limited_search, iterative_deepening_search, uniform_cost_search,
    best_first_search, a_star_search, hill_climbing, simulated_annealing,
    local_beam_search, minimax, alpha_beta, ac3, basic_backtracking,
    backtracking_with_fc, backtracking_with_mrv, min_conflicts,
    kmeans, kmedoids, cluster_purity, Perceptron, DeltaRule, MLP,
    to_one_hot, cross_entropy_loss, accuracy, is_valid_value
)

# Set page configuration with a premium dark look
st.set_page_config(
    page_title="AI Disease Diagnostics Portal",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Proactive HSL Dark Theme and Glassmorphic styling (inspired by template designs)
# Ultra-Premium Aesthetic Design System with 3D Animations
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700;800;900&display=swap" rel="stylesheet">
<style>
    @keyframes popIn3D {
        0% { opacity: 0; transform: perspective(1200px) translateZ(-80px) translateY(20px) rotateX(6deg); }
        100% { opacity: 1; transform: perspective(1200px) translateZ(0) translateY(0) rotateX(0); }
    }
    @keyframes float3D {
        0%, 100% { transform: translateY(0) rotateX(0) rotateY(0); }
        50% { transform: translateY(-8px) rotateX(2deg) rotateY(-1deg); }
    }
    @keyframes auroraShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes borderGlow {
        0%, 100% { border-color: rgba(0,240,255,0.15); box-shadow: 0 0 20px rgba(0,240,255,0.05); }
        50% { border-color: rgba(139,92,246,0.25); box-shadow: 0 0 30px rgba(139,92,246,0.1); }
    }
    @keyframes pulseCore {
        0%, 100% { transform: scale(1); box-shadow: 0 0 40px rgba(0,240,255,0.5), 0 0 80px rgba(139,92,246,0.3); }
        50% { transform: scale(1.05); box-shadow: 0 0 60px rgba(0,240,255,0.7), 0 0 100px rgba(139,92,246,0.5); }
    }
    @keyframes spinOrbit { 100% { transform: rotate(360deg); } }
    @keyframes spinOrbitReverse { 100% { transform: rotate(-360deg); } }
    @keyframes shimmer {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }
    @keyframes titleFloat {
        0%, 100% { transform: translateY(0) rotateX(0); }
        50% { transform: translateY(-5px) rotateX(3deg); }
    }
    @keyframes gridScroll {
        from { background-position: 0 0, 0 0; }
        to { background-position: 0 50px, 50px 0; }
    }
    @keyframes dividerSweep {
        from { background-position: -200% 0; }
        to { background-position: 200% 0; }
    }
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(30px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* ═══════════════ BASE ═══════════════ */
    body {
        background-color: #050816 !important;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stMainContainer"], .main {
        background: transparent !important;
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, sans-serif;
    }
    .stApp::before {
        content: "";
        position: fixed; inset: 0; z-index: -3;
        background:
            radial-gradient(ellipse 80% 60% at 20% 10%, rgba(0,240,255,0.06) 0%, transparent 60%),
            radial-gradient(ellipse 60% 50% at 80% 20%, rgba(139,92,246,0.06) 0%, transparent 55%),
            radial-gradient(ellipse 70% 40% at 50% 90%, rgba(236,72,153,0.04) 0%, transparent 50%);
        pointer-events: none;
        animation: auroraShift 20s ease-in-out infinite;
        background-size: 200% 200%;
    }
    .block-container { overflow-x: hidden !important; max-width: 100vw !important; }
    .stApp > header, .stApp .main, [data-testid="stSidebar"] { position: relative; z-index: 2; }

    /* ═══════════════ PERSPECTIVE GRID FLOOR ═══════════════ */
    .grid-scene {
        position: fixed; inset: 0; z-index: -2; pointer-events: none;
        overflow: hidden; perspective: 800px; perspective-origin: 50% 30%;
    }
    .grid-scene .floor {
        position: absolute; left: 50%; bottom: -50vh;
        width: 250vw; height: 160vh; margin-left: -125vw;
        background-image:
            linear-gradient(rgba(0,240,255,0.08) 1px, transparent 1px),
            linear-gradient(90deg, rgba(139,92,246,0.08) 1px, transparent 1px);
        background-size: 50px 50px;
        transform: rotateX(70deg);
        animation: gridScroll 20s linear infinite;
        mask-image: radial-gradient(ellipse at center top, #000 20%, transparent 70%);
        -webkit-mask-image: radial-gradient(ellipse at center top, #000 20%, transparent 70%);
        opacity: 0.6;
    }

    /* ═══════════════ TYPOGRAPHY ═══════════════ */
    .portal-title {
        font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(135deg, #ffffff 30%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        letter-spacing: -0.04rem;
        margin-bottom: 0.3rem;
        animation: titleFloat 6s ease-in-out infinite;
        transform-style: preserve-3d;
        text-shadow: 0 4px 20px rgba(167, 139, 250, 0.15);
    }

    /* ═══════════════ GLASS CARDS ═══════════════ */
    .glass-card {
        background: linear-gradient(135deg, rgba(15,23,42,0.7) 0%, rgba(10,15,30,0.8) 100%);
        backdrop-filter: blur(20px) saturate(180%);
        -webkit-backdrop-filter: blur(20px) saturate(180%);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px;
        padding: 1.6rem;
        margin-bottom: 1.2rem;
        position: relative;
        overflow: hidden;
        transform-style: preserve-3d;
        transition: all 0.5s cubic-bezier(0.4, 0, 0.2, 1);
        animation: popIn3D 0.7s ease-out forwards, borderGlow 6s ease-in-out infinite;
        box-shadow: 0 4px 24px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.04);
    }
    .glass-card::before {
        content: "";
        position: absolute; top: 0; left: -100%; width: 60%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.03), transparent);
        animation: shimmer 8s ease-in-out infinite;
        pointer-events: none;
    }
    .glass-card:hover {
        border-color: rgba(0,240,255,0.2);
        transform: perspective(1200px) rotateX(2deg) rotateY(-2deg) translateY(-4px) translateZ(8px);
        box-shadow: 0 20px 50px -15px rgba(0,240,255,0.15), 0 10px 30px -10px rgba(139,92,246,0.12), inset 0 1px 1px rgba(255,255,255,0.08);
    }

    /* ═══════════════ STAT CARDS (replacing hex) ═══════════════ */
    .hex-card {
        position: relative;
        width: 180px; height: 100px;
        background: linear-gradient(135deg, rgba(15,23,42,0.8), rgba(10,15,30,0.9));
        border: 1px solid rgba(0,240,255,0.12);
        border-radius: 16px;
        display: flex; justify-content: center; align-items: center;
        margin: 0.6rem;
        transition: all 0.5s cubic-bezier(0.4, 0, 0.2, 1);
        transform-style: preserve-3d;
        animation: popIn3D 0.6s ease-out forwards, borderGlow 5s ease-in-out infinite;
        overflow: hidden;
        clip-path: none;
    }
    .hex-card::before {
        content: ''; position: absolute; inset: 0;
        background: linear-gradient(135deg, rgba(0,240,255,0.05), transparent 60%);
        border-radius: 16px; z-index: 0;
    }
    .hex-card:hover {
        transform: translateY(-8px) scale(1.05);
        border-color: rgba(0,240,255,0.35);
        box-shadow: 0 15px 40px -10px rgba(0,240,255,0.2);
    }
    .hex-content { position: relative; z-index: 2; text-align: center; padding: 0.8rem; }
    .hex-title {
        display: block; font-size: 0.6rem; font-weight: 700; color: #64748b;
        letter-spacing: 0.15em; text-transform: uppercase; margin-bottom: 0.3rem;
        font-family: 'Space Grotesk', sans-serif;
    }
    .hex-val {
        display: block; font-size: 1.6rem; font-weight: 800;
        background: linear-gradient(135deg, #00f0ff, #8b5cf6);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }

    /* ═══════════════ METRIC BADGES ═══════════════ */
    .metric-badge {
        display: inline-block; padding: 0.4em 0.8em; font-size: 0.8em;
        font-weight: 700; color: #fff; border-radius: 30px; margin-right: 0.4rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.3);
    }
    .badge-primary { background: linear-gradient(135deg, #0ea5e9, #0284c7); }
    .badge-success { background: linear-gradient(135deg, #10b981, #059669); }
    .badge-warning { background: linear-gradient(135deg, #f59e0b, #d97706); }
    .badge-danger { background: linear-gradient(135deg, #ef4444, #dc2626); }

    /* ═══════════════ SIDEBAR ═══════════════ */
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(5,8,22,0.95) 0%, rgba(10,15,35,0.95) 100%) !important;
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(0,240,255,0.06) !important;
    }
    div[data-testid="stRadio"] > div {
        background: rgba(15,23,42,0.3) !important;
        border-radius: 14px !important;
        border: 1px solid rgba(255,255,255,0.04) !important;
        padding: 0.6rem !important;
    }
    div[data-testid="stRadio"] label {
        background: rgba(255,255,255,0.02) !important;
        border: 1px solid rgba(255,255,255,0.04) !important;
        border-radius: 10px !important;
        padding: 0.7rem 1.2rem !important;
        margin-bottom: 0.4rem !important;
        transition: all 0.3s ease !important;
        cursor: pointer !important;
        color: #64748b !important;
        font-weight: 500 !important;
        font-family: 'Inter', sans-serif !important;
    }
    div[data-testid="stRadio"] label:hover {
        background: rgba(0,240,255,0.04) !important;
        border-color: rgba(0,240,255,0.2) !important;
        color: #e2e8f0 !important;
        transform: translateX(4px) !important;
    }
    div[data-testid="stRadio"] label[data-checked="true"] {
        background: linear-gradient(135deg, rgba(0,240,255,0.08), rgba(139,92,246,0.08)) !important;
        border-color: rgba(0,240,255,0.3) !important;
        color: #f1f5f9 !important;
        box-shadow: 0 2px 12px rgba(0,240,255,0.12) !important;
    }
    div[data-testid="stRadio"] label > div:first-of-type { display: none !important; }
    div[data-testid="stRadio"] label [data-testid="stMarkdownContainer"] { margin-left: 0 !important; font-size: 0.95rem !important; }
    div[data-testid="stRadio"] label { padding: 0.7rem 1.3rem !important; margin-left: 0 !important; }

    /* ═══════════════ BUTTONS ═══════════════ */
    .stButton>button {
        background: linear-gradient(135deg, rgba(0,240,255,0.08), rgba(139,92,246,0.08)) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(0,240,255,0.2) !important;
        border-radius: 10px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: 0.05em !important;
        transition: all 0.4s cubic-bezier(0.34,1.56,0.64,1) !important;
        transform-style: preserve-3d;
        position: relative;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, rgba(0,240,255,0.15), rgba(139,92,246,0.15)) !important;
        border-color: rgba(0,240,255,0.4) !important;
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 8px 25px rgba(0,240,255,0.15), 0 4px 15px rgba(139,92,246,0.1) !important;
    }
    .stButton>button:active {
        transform: translateY(1px) scale(0.98) !important;
    }

    /* ═══════════════ TABS ═══════════════ */
    button[data-baseweb="tab"] {
        background: rgba(15,23,42,0.4) !important;
        border: 1px solid rgba(255,255,255,0.04) !important;
        border-radius: 10px !important;
        padding: 0.5rem 1.5rem !important;
        margin-right: 0.5rem !important;
        transition: all 0.3s ease !important;
        color: #64748b !important;
        font-weight: 500 !important;
        font-family: 'Inter', sans-serif !important;
    }
    button[data-baseweb="tab"]:hover {
        color: #e2e8f0 !important;
        border-color: rgba(0,240,255,0.2) !important;
        background: rgba(0,240,255,0.04) !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, rgba(0,240,255,0.1), rgba(139,92,246,0.1)) !important;
        border-color: rgba(0,240,255,0.3) !important;
        color: #f1f5f9 !important;
        box-shadow: 0 4px 15px rgba(0,240,255,0.12) !important;
        font-weight: 600 !important;
    }

    /* ═══════════════ SELECTS ═══════════════ */
    div[data-baseweb="select"] {
        background: rgba(15,23,42,0.5) !important;
        border-radius: 10px !important;
        border: 1px solid rgba(255,255,255,0.06) !important;
        transition: all 0.3s ease !important;
    }
    div[data-baseweb="select"]:hover {
        border-color: rgba(0,240,255,0.25) !important;
        box-shadow: 0 0 12px rgba(0,240,255,0.08) !important;
    }
    div[data-baseweb="select"] div { color: #e2e8f0 !important; }

    /* ═══════════════ DIVIDER ═══════════════ */
    .glow-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0,240,255,0.3), rgba(139,92,246,0.3), transparent);
        background-size: 200% 100%;
        margin: 1.5rem 0;
        animation: dividerSweep 6s linear infinite;
    }

    /* ═══════════════ PLANET/ORB ═══════════════ */
    .planet-container {
        position: relative; width: 200px; height: 200px;
        display: flex; justify-content: center; align-items: center; margin: 0 auto;
    }
    .planet-core {
        position: absolute; width: 100px; height: 100px; border-radius: 50%;
        background: radial-gradient(circle at 35% 35%, #00f0ff 0%, #8b5cf6 50%, #1e1b4b 100%);
        box-shadow: 0 0 40px rgba(0,240,255,0.5), 0 0 80px rgba(139,92,246,0.3), inset -8px -8px 20px rgba(0,0,0,0.5);
        animation: pulseCore 4s infinite ease-in-out;
    }
    .orbit { position: absolute; border: 1px solid rgba(0,240,255,0.12); border-radius: 50%; }
    .orbit-1 { width: 150px; height: 150px; animation: spinOrbit 12s linear infinite; }
    .orbit-2 { width: 190px; height: 190px; animation: spinOrbitReverse 20s linear infinite; border-color: rgba(139,92,246,0.12); }

    /* ═══════════════ DATAFRAMES ═══════════════ */
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(255,255,255,0.04) !important;
        border-radius: 12px !important;
        overflow: hidden;
    }

    /* ═══════════════ WELCOME SVG ═══════════════ */
    #welcome-svg {
        animation: float3D 8s ease-in-out infinite;
        transform-style: preserve-3d;
    }

    /* ═══════════════ REDUCED MOTION ═══════════════ */
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation-duration: 0.01ms !important; }
    }
</style>

<!-- 3D Perspective Grid Floor -->
<div class="grid-scene" aria-hidden="true"><div class="floor"></div></div>

<!-- Three.js Container -->
<div id="threejs-container" style="position:fixed;top:0;left:0;width:100vw;height:100vh;z-index:0;pointer-events:none;"></div>

""", unsafe_allow_html=True)

# ==============================================================================
# GLOBAL 3D ANIMATION ENGINE (base64-encoded to prevent HTML attribute escaping)
# ==============================================================================
_ANIMATION_JS = """
if (!window.parallaxAdded) {
    window.parallaxAdded = true;
    
    // 1. Enhanced Parallax for Glass Cards & SVG
    document.addEventListener('mousemove', function(e) {
        let x = (window.innerWidth / 2 - e.pageX) / 30;
        let y = (window.innerHeight / 2 - e.pageY) / 30;
        
        let svg = document.getElementById('welcome-svg');
        if(svg) { svg.style.transform = `perspective(1000px) rotateY(${x}deg) rotateX(${y}deg) translateZ(40px)`; }
        
        // Add subtle parallax to all glass cards
        let cards = document.querySelectorAll('.glass-card');
        cards.forEach(card => {
            let rect = card.getBoundingClientRect();
            let cardCenterX = rect.left + rect.width / 2;
            let cardCenterY = rect.top + rect.height / 2;
            let cardX = (cardCenterX - e.pageX) / 40;
            let cardY = (cardCenterY - e.pageY) / 40;
            card.style.transform = `perspective(1200px) rotateY(${-cardX}deg) rotateX(${cardY}deg)`;
        });
    });

    // 2. Load Three.js and initialize scenes
    const script = document.createElement('script');
    script.src = 'https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js';
    script.onload = () => {
        
                // --- 2A. BACKGROUND PARTICLE NETWORK INITIALIZATION ---
        const initBackgroundParticles = () => {
            const container = document.getElementById('threejs-container');
            if (!container) return;
            if (container.querySelector('canvas')) return;
            
            if (window.threeJsAnimId) cancelAnimationFrame(window.threeJsAnimId);
            if (window.activeThreeRenderer) {
                try { window.activeThreeRenderer.dispose(); } catch(e) {}
            }
            
            const scene = new THREE.Scene();
            const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 1000);
            camera.position.z = 400;
            
            const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
            renderer.setSize(window.innerWidth, window.innerHeight);
            renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
            container.appendChild(renderer.domElement);
            
            const particles = new THREE.Group();
            scene.add(particles);
            
            const particleCount = 400;
            const geometry = new THREE.BufferGeometry();
            const positions = new Float32Array(particleCount * 3);
            const velocities = [];
            
            for (let i = 0; i < particleCount; i++) {
                positions[i * 3] = (Math.random() - 0.5) * 1000;
                positions[i * 3 + 1] = (Math.random() - 0.5) * 1000;
                positions[i * 3 + 2] = (Math.random() - 0.5) * 1000;
                
                velocities.push({
                    x: (Math.random() - 0.5) * 0.5,
                    y: (Math.random() - 0.5) * 0.5,
                    z: (Math.random() - 0.5) * 0.5
                });
            }
            
            geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
            
            const material = new THREE.PointsMaterial({
                color: 0x00f0ff,
                size: 2.5,
                transparent: true,
                opacity: 0.6
            });
            
            const pointCloud = new THREE.Points(geometry, material);
            particles.add(pointCloud);
            
            const lineMaterial = new THREE.LineBasicMaterial({
                color: 0x8b5cf6,
                transparent: true,
                opacity: 0.15
            });
            
            const lineGeometry = new THREE.BufferGeometry();
            const linesMesh = new THREE.LineSegments(lineGeometry, lineMaterial);
            particles.add(linesMesh);
            
            let mouseX = 0, mouseY = 0;
            document.addEventListener('mousemove', (e) => {
                mouseX = (e.clientX - window.innerWidth / 2) * 0.05;
                mouseY = (e.clientY - window.innerHeight / 2) * 0.05;
            });
            
            const animate = () => {
                window.threeJsAnimId = requestAnimationFrame(animate);
                
                const positions = pointCloud.geometry.attributes.position.array;
                
                for (let i = 0; i < particleCount; i++) {
                    positions[i * 3] += velocities[i].x;
                    positions[i * 3 + 1] += velocities[i].y;
                    positions[i * 3 + 2] += velocities[i].z;
                    
                    if (Math.abs(positions[i * 3]) > 500) velocities[i].x *= -1;
                    if (Math.abs(positions[i * 3 + 1]) > 500) velocities[i].y *= -1;
                    if (Math.abs(positions[i * 3 + 2]) > 500) velocities[i].z *= -1;
                }
                pointCloud.geometry.attributes.position.needsUpdate = true;
                
                const linePositions = [];
                for (let i = 0; i < particleCount; i++) {
                    for (let j = i + 1; j < particleCount; j++) {
                        const dx = positions[i * 3] - positions[j * 3];
                        const dy = positions[i * 3 + 1] - positions[j * 3 + 1];
                        const dz = positions[i * 3 + 2] - positions[j * 3 + 2];
                        const distSq = dx * dx + dy * dy + dz * dz;
                        
                        if (distSq < 15000) {
                            linePositions.push(
                                positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2],
                                positions[j * 3], positions[j * 3 + 1], positions[j * 3 + 2]
                            );
                        }
                    }
                }
                linesMesh.geometry.setAttribute('position', new THREE.Float32BufferAttribute(linePositions, 3));
                
                camera.position.x += (mouseX - camera.position.x) * 0.05;
                camera.position.y += (-mouseY - camera.position.y) * 0.05;
                camera.lookAt(scene.position);
                
                renderer.render(scene, camera);
            };
            animate();
            
            window.activeThreeRenderer = renderer;
            
            window.addEventListener('resize', () => {
                camera.aspect = window.innerWidth / window.innerHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(window.innerWidth, window.innerHeight);
            });
        };
        
        // --- 2B. HERO 3D NEURAL NET SPHERE INITIALIZATION ---
        const initHeroSphere = () => {
            const heroContainer = document.getElementById('hero-3d-container');
            if (!heroContainer) return;
            if (heroContainer.querySelector('canvas')) return;
            
            if (window.heroAnimId) {
                cancelAnimationFrame(window.heroAnimId);
            }
            if (window.activeHeroRenderer) {
                try {
                    window.activeHeroRenderer.dispose();
                } catch(e) {}
            }
            
            const heroScene = new THREE.Scene();
            const heroCamera = new THREE.PerspectiveCamera(60, 1, 0.1, 1000);
            const heroRenderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
            
            heroRenderer.setSize(450, 450);
            heroRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
            heroContainer.appendChild(heroRenderer.domElement);
            
            const nodeCount = 45;
            const nodeRadius = 3.5;
            
            const nodesGroup = new THREE.Group();
            heroScene.add(nodesGroup);
            
            const positions = [];
            const phi = Math.PI * (3 - Math.sqrt(5));
            
            for (let i = 0; i < nodeCount; i++) {
                const y = 1 - (i / (nodeCount - 1)) * 2;
                const radiusAtY = Math.sqrt(1 - y * y);
                const theta = phi * i;
                
                const x = Math.cos(theta) * radiusAtY;
                const z = Math.sin(theta) * radiusAtY;
                
                positions.push(new THREE.Vector3(x * nodeRadius, y * nodeRadius, z * nodeRadius));
            }
            
            const lineMaterial = new THREE.LineBasicMaterial({
                color: 0x8b5cf6,
                transparent: true,
                opacity: 0.25
            });
            
            const linesGroup = new THREE.Group();
            nodesGroup.add(linesGroup);
            
            for (let i = 0; i < nodeCount; i++) {
                for (let j = i + 1; j < nodeCount; j++) {
                    const dist = positions[i].distanceTo(positions[j]);
                    if (dist < 2.5) {
                        const points = [positions[i], positions[j]];
                        const lineGeo = new THREE.BufferGeometry().setFromPoints(points);
                        const line = new THREE.Line(lineGeo, lineMaterial);
                        linesGroup.add(line);
                    }
                }
            }
            
            const nodeGeometry = new THREE.SphereGeometry(0.08, 8, 8);
            const nodeMaterial = new THREE.MeshBasicMaterial({
                color: 0x00f0ff,
                transparent: true,
                opacity: 0.9
            });
            
            positions.forEach(pos => {
                const mesh = new THREE.Mesh(nodeGeometry, nodeMaterial);
                mesh.position.copy(pos);
                nodesGroup.add(mesh);
            });
            
            heroCamera.position.z = 7;
            
            let heroMouseX = 0;
            let heroMouseY = 0;
            const onHeroMouseMove = (e) => {
                const rect = heroContainer.getBoundingClientRect();
                if (rect.width > 0 && rect.height > 0) {
                    heroMouseX = ((e.clientX - rect.left) / rect.width) * 2 - 1;
                    heroMouseY = -((e.clientY - rect.top) / rect.height) * 2 + 1;
                }
            };
            document.addEventListener('mousemove', onHeroMouseMove);
            
            let heroClock = new THREE.Clock();
            const animateHero = () => {
                if (!document.getElementById('hero-3d-container')) {
                    heroRenderer.dispose();
                    document.removeEventListener('mousemove', onHeroMouseMove);
                    return;
                }
                
                window.heroAnimId = requestAnimationFrame(animateHero);
                const elapsed = heroClock.getElapsedTime();
                
                nodesGroup.rotation.y = elapsed * 0.15;
                nodesGroup.rotation.x = elapsed * 0.08;
                
                const pulse = 1.0 + Math.sin(elapsed * 2.0) * 0.05;
                nodesGroup.scale.set(pulse, pulse, pulse);
                
                if (Math.abs(heroMouseX) < 2 && Math.abs(heroMouseY) < 2) {
                    nodesGroup.rotation.y += heroMouseX * 0.02;
                    nodesGroup.rotation.x += -heroMouseY * 0.02;
                }
                
                heroRenderer.render(heroScene, heroCamera);
            };
            animateHero();
            
            window.activeHeroRenderer = heroRenderer;
        };
        
        // Execute initializations
        initBackgroundParticles();
        initHeroSphere();
        
        // Streamlit polling helper to handle reactive page updates
        if (!window.streamlitObserver) {
            window.streamlitObserver = new MutationObserver(() => {
                initBackgroundParticles();
                initHeroSphere();
            });
            window.streamlitObserver.observe(document.body, { childList: true, subtree: true });
        }
    };
    document.head.appendChild(script);
}
"""
_b64_encoded = base64.b64encode(_ANIMATION_JS.encode()).decode()

import streamlit.components.v1 as components
components.html(
    '<script>'
    '(function(){'
    'if(window.parent._animLoaded)return;'
    'window.parent._animLoaded=true;'
    'var s=window.parent.document.createElement("script");'
    's.textContent=atob("' + _b64_encoded + '");'
    'window.parent.document.head.appendChild(s);'
    '})();'
    '</script>',
    height=0
)


# ==============================================================================
# ROBUST DATA LOADING SYSTEM WITH FALLBACKS
# ==============================================================================

@st.cache_resource
def load_and_preprocess_data():
    workspace_dir = "c:\\Users\\User\\Desktop\\AI_PROJECT"
    paths = {
        "dataset": os.path.join(workspace_dir, "dataset", "dataset.csv"),
        "severity": os.path.join(workspace_dir, "dataset", "Symptom-severity (1).csv"),
        "desc": os.path.join(workspace_dir, "dataset", "symptom_Description.csv"),
        "precaution": os.path.join(workspace_dir, "dataset", "symptom_precaution.csv")
    }
    
    # Load dataframes
    df_raw = pd.read_csv(paths["dataset"])
    severity_df = pd.read_csv(paths["severity"])
    desc_df = pd.read_csv(paths["desc"])
    precaution_df = pd.read_csv(paths["precaution"])
    
    # Clean Symptom severity
    severity_df.columns = severity_df.columns.str.strip()
    severity_df['Symptom'] = severity_df['Symptom'].str.strip()
    severity_dict = dict(zip(severity_df['Symptom'], severity_df['weight']))
    
    # Clean main dataset
    df = df_raw.copy()
    symptom_cols = [c for c in df.columns if c.startswith("Symptom_")]
    for col in symptom_cols + ["Disease"]:
        df[col] = df[col].astype(str).str.strip()
    df[symptom_cols] = df[symptom_cols].replace("nan", np.nan)
    df[symptom_cols] = df[symptom_cols].fillna("__none__")
    
    # Parse Disease symptoms
    disease_symptoms = {}
    for _, row in df.iterrows():
        disease = row['Disease'].strip()
        sympts = [str(row[c]).strip() for c in symptom_cols if pd.notna(row[c]) and str(row[c]).strip() != '__none__']
        if disease not in disease_symptoms:
            disease_symptoms[disease] = set()
        disease_symptoms[disease].update(sympts)
    
    # Build unique disease lists
    all_diseases = sorted(df['Disease'].unique())
    
    # Pre-encode target classes
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    df["Disease_enc"] = le.fit_transform(df["Disease"])
    
    # Build binary presence matrix for ML
    df["_idx"] = df.index
    long = (df[["_idx", "Disease_enc"] + symptom_cols]
            .melt(id_vars=["_idx", "Disease_enc"],
                  value_vars=symptom_cols,
                  value_name="symptom")
            .query("symptom != '__none__'")
            .copy())
    long["symptom"] = long["symptom"].str.strip()
    
    binary = (long
              .groupby(["_idx", "symptom"])
              .size()
              .unstack(fill_value=0)
              .clip(upper=1))
    
    binary = binary.join(df.set_index("_idx")[["Disease_enc"]])
    
    X_all = binary.drop("Disease_enc", axis=1).values.astype(float)
    y_all = binary["Disease_enc"].values.astype(int)
    feature_names = list(binary.drop("Disease_enc", axis=1).columns)
    
    # Clean Description
    desc_df['Disease'] = desc_df['Disease'].str.strip()
    desc_dict = dict(zip(desc_df['Disease'], desc_df['Description']))
    
    # Clean Precaution
    precaution_df['Disease'] = precaution_df['Disease'].str.strip()
    prec_cols = [c for c in precaution_df.columns if c.startswith('Precaution')]
    precaution_dict = {}
    for _, row in precaution_df.iterrows():
        dis = row['Disease']
        precs = [row[c].strip() for c in prec_cols if pd.notna(row[c]) and str(row[c]).strip() != '']
        precaution_dict[dis] = precs
        
    symptom_graph = build_graph(df)
    
    return {
        "df_raw": df_raw,
        "df_clean": df,
        "severity_dict": severity_dict,
        "disease_symptoms": disease_symptoms,
        "all_diseases": all_diseases,
        "label_encoder": le,
        "X_all": X_all,
        "y_all": y_all,
        "feature_names": feature_names,
        "desc_dict": desc_dict,
        "precaution_dict": precaution_dict,
        "symptom_graph": symptom_graph
    }

# Load the resources
try:
    data_res = load_and_preprocess_data()
except Exception as e:
    st.error(f"Error loading system datasets: {e}. Please ensure data resides in your `/dataset` workspace folder.")
    st.stop()

# Sidebar Setup
st.sidebar.markdown("<div style='text-align: center;'><h2 style='color: #60A5FA; font-weight: 800; margin-bottom: 0.1rem;'>🧬 AI Portal</h2><p style='color: #9CA3AF; font-size: 0.85rem;'>Disease Prediction & Diagnostic Suite</p></div>", unsafe_allow_html=True)
st.sidebar.markdown("<div class='glow-divider'></div>", unsafe_allow_html=True)

menu_choice = st.sidebar.radio(
    "Choose Phase Workspace:",
    [
        "🌌 Portal Welcome & Overview",
        "📊 1. Dataset Explorer",
        "🔍 2. Search Agent Arena",
        "🧩 3. CSP Symptom Solver",
        "🤖 4. ML Clustering & Classifiers",
        "🧠 5. Deep Learning MLP Studio"
    ]
)

# Initialize Session State
if 'mlp_model' not in st.session_state:
    st.session_state['mlp_model'] = None
if 'perceptron_model' not in st.session_state:
    st.session_state['perceptron_model'] = None
if 'delta_model' not in st.session_state:
    st.session_state['delta_model'] = None


# ==============================================================================
# PAGE 0: PORTAL OVERVIEW & WELCOME (Template 2)
# ==============================================================================
if menu_choice == "🌌 Portal Welcome & Overview":
    st.markdown("""
<div style="display: flex; justify-content: space-between; align-items: center; padding: 1.5rem 2rem; position: relative; z-index: 20; margin-bottom: 2rem; background: rgba(15, 23, 42, 0.3); backdrop-filter: blur(10px); border-bottom: 1px solid rgba(255, 255, 255, 0.05); border-radius: 16px;">
<div style="display: flex; align-items: center; gap: 12px;">
<div style="width: 28px; height: 28px; background: linear-gradient(135deg, #00f0ff, #8b5cf6); border-radius: 6px; display: flex; align-items: center; justify-content: center; font-weight: 900; color: #050816; font-size: 0.95rem; font-family: 'Space Grotesk', sans-serif;">N</div>
<span style="font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.1rem; letter-spacing: 0.05em; background: linear-gradient(135deg, #ffffff, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">NEURAL DIAGNOSTICS</span>
</div>
<div style="display: flex; gap: 2rem; font-size: 0.9rem; color: #94a3b8; align-items: center; font-weight: 500;">
<span style="color: #00f0ff; cursor: pointer; transition: color 0.3s;">Portal Home</span>
<span style="cursor: pointer; transition: color 0.3s;" onmouseover="this.style.color='#fff'" onmouseout="this.style.color='#94a3b8'">Workspace Overview</span>
<span style="cursor: pointer; transition: color 0.3s;" onmouseover="this.style.color='#fff'" onmouseout="this.style.color='#94a3b8'">Clinical Models</span>
<span style="cursor: pointer; transition: color 0.3s;" onmouseover="this.style.color='#fff'" onmouseout="this.style.color='#94a3b8'">System Docs</span>
<button style="background: linear-gradient(135deg, rgba(0,240,255,0.1), rgba(139,92,246,0.1)); color: #fff; border: 1px solid rgba(0,240,255,0.3); border-radius: 8px; padding: 0.5rem 1.5rem; font-size: 0.8rem; font-weight: 600; cursor: pointer; transition: all 0.3s;" onmouseover="this.style.borderColor='rgba(0,240,255,0.6)'; this.style.background='rgba(0,240,255,0.15)'" onmouseout="this.style.borderColor='rgba(0,240,255,0.3)'; this.style.background='rgba(0,240,255,0.1)'">CONNECT SYSTEM</button>
</div>
</div>

<div style="display: flex; align-items: center; justify-content: space-between; position: relative; min-height: 65vh; overflow: visible; flex-direction: row; gap: 2rem;">
<!-- Left Typography Section -->
<div style="z-index: 10; width: 55%; padding-left: 2rem; animation: popIn3D 1s cubic-bezier(0.2, 0.8, 0.2, 1) forwards;">
<div style="display: inline-flex; align-items: center; gap: 8px; padding: 6px 16px; background: rgba(0, 240, 255, 0.08); border: 1px solid rgba(0, 240, 255, 0.25); border-radius: 20px; font-size: 0.75rem; font-weight: 700; color: #00f0ff; letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 1.5rem; box-shadow: 0 4px 15px rgba(0,240,255,0.1);">Cognitive Diagnostics Suite</div>
<h1 style="font-family: 'Space Grotesk', sans-serif; font-size: 3.8rem; font-weight: 800; line-height: 1.15; margin-bottom: 1.5rem; letter-spacing: -0.03em; background: linear-gradient(135deg, #ffffff 40%, #a78bfa 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-shadow: 0 4px 20px rgba(167,139,250,0.15);">Intelligent Diagnostic<br><span style="background: linear-gradient(135deg, #00f0ff 0%, #8b5cf6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Decision Portal</span></h1>
<p style="color: #94a3b8; font-size: 1.1rem; line-height: 1.7; margin-bottom: 2rem; font-weight: 300; max-width: 90%;">
Welcome to the ultimate clinical decision support environment. This multi-phase portal combines graph-based search algorithms, constraint satisfaction engines, and deep neural architectures to analyze disease patterns and recommend therapeutic action paths.
</p>
<div style="display: flex; gap: 1rem;">
<button onclick="document.querySelector('div[data-testid=\'stSidebar\']').scrollIntoView({behavior: \'smooth\'})" style="background: linear-gradient(135deg, rgba(0,240,255,0.15), rgba(139,92,246,0.15)); color: #fff; border: 1px solid rgba(0,240,255,0.4); border-radius: 12px; padding: 0.8rem 2.2rem; font-size: 0.85rem; font-weight: 600; letter-spacing: 0.05em; cursor: pointer; transition: all 0.3s ease; box-shadow: 0 4px 20px rgba(0,240,255,0.15);" onmouseover="this.style.transform='translateY(-2px)'; this.style.boxShadow='0 6px 25px rgba(0,240,255,0.25)'" onmouseout="this.style.transform='none'; this.style.boxShadow='0 4px 20px rgba(0,240,255,0.15)'">LAUNCH WORKSPACE</button>
<button onclick="window.open('https://github.com', '_blank')" style="background: rgba(255,255,255,0.03); color: #e2e8f0; border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 0.8rem 2.2rem; font-size: 0.85rem; font-weight: 600; letter-spacing: 0.05em; cursor: pointer; transition: all 0.3s ease;" onmouseover="this.style.background='rgba(255,255,255,0.06)'; this.style.transform='translateY(-2px)'" onmouseout="this.style.background='rgba(255,255,255,0.03)'; this.style.transform='none'">VIEW ARCHITECTURE</button>
</div>
</div>

<!-- Right Column: Interactive 3D Sphere -->
<div style="width: 45%; display: flex; justify-content: center; align-items: center; z-index: 10; position: relative;">
<div style="position: relative; width: 450px; height: 450px; display: flex; justify-content: center; align-items: center; animation: float3D 8s ease-in-out infinite;">
<div style="position: absolute; width: 350px; height: 350px; background: radial-gradient(circle, rgba(0,240,255,0.05) 0%, rgba(139,92,246,0.03) 50%, transparent 70%); pointer-events: none; filter: blur(30px); z-index: -1;"></div>
<div id="hero-3d-container" style="width: 450px; height: 450px; z-index: 2;"></div>
</div>
</div>
</div>


""", unsafe_allow_html=True)


# ==============================================================================
# PAGE 1: DATASET EXPLORER
# ==============================================================================
elif menu_choice == "📊 1. Dataset Explorer":
    # Header layout
    st.markdown(f"<div class='portal-title'>Disease Symptom Analytics Pro</div>", unsafe_allow_html=True)
    st.markdown("<p style='color: #9CA3AF; margin-top:-0.5rem;'>Artificial Intelligence lab platform demonstrating symbolic models, classical searching, constraint reasoning, and custom deep learning agents.</p>", unsafe_allow_html=True)
    st.markdown("<div class='glow-divider' style='margin: 0.5rem 0 1.5rem 0;'></div>", unsafe_allow_html=True)

    st.markdown("### 📊 Phase 1: Data Analytics & Network Foundation")
    
    st.markdown(f"""
    <div style="display: flex; justify-content: center; flex-wrap: wrap; margin: 1.5rem 0 2.5rem 0;">
        <div class="hex-card">
            <div class="hex-content">
                <span class="hex-title">RECORDS</span>
                <span class="hex-val">{data_res['df_raw'].shape[0]}</span>
            </div>
        </div>
        <div class="hex-card">
            <div class="hex-content">
                <span class="hex-title">DISEASES</span>
                <span class="hex-val">{len(data_res['all_diseases'])}</span>
            </div>
        </div>
        <div class="hex-card">
            <div class="hex-content">
                <span class="hex-title">SYMPTOMS</span>
                <span class="hex-val">{len(data_res['feature_names'])}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["👁️ Raw Data Inspector", "🔬 Disease & Symptom Distributions", "🕸️ Symptom Co-occurrence Network"])
    
    with tab1:
        st.markdown("#### Patient Diagnosis Register (First 50 profiles)")
        st.dataframe(data_res["df_clean"].head(50), height=350, use_container_width=True)
        
        st.markdown("<div class='glow-divider'></div>", unsafe_allow_html=True)
        st.markdown("#### 🩺 Clinical Dictionary Lookup")
        
        lookup_col1, lookup_col2 = st.columns([1, 2])
        with lookup_col1:
            lookup_sym = st.selectbox("Select Symptom to Lookup:", sorted(data_res["feature_names"]))
            wt = data_res["severity_dict"].get(lookup_sym, "N/A")
            color_wt = "#DC2626" if (isinstance(wt, int) and wt >= 5) else ("#F59E0B" if (isinstance(wt, int) and wt >= 3) else "#10B981")
            st.markdown(f"""
            <div class='glass-card' style='text-align: center; border-left: 5px solid {color_wt};'>
                <span style='color: #9CA3AF;'>Symptom Severity Weight</span>
                <h1 style='color: {color_wt}; font-weight: 900; margin: 0.5rem 0;'>{wt}</h1>
                <p style='color: #9CA3AF; font-size: 0.8rem;'>On a standard clinical scale (1 to 7)</p>
            </div>
            """, unsafe_allow_html=True)
            
        with lookup_col2:
            st.markdown("##### Clinical Disease Information Lookup")
            lookup_disease = st.selectbox("Select Disease to View Description & Precautions:", data_res["all_diseases"])
            desc = data_res["desc_dict"].get(lookup_disease, "No description available.")
            precs = data_res["precaution_dict"].get(lookup_disease, [])
            
            st.markdown(f"""
            <div class='glass-card'>
                <h6 style='color: #60A5FA; margin-bottom: 0.5rem;'>Medical Description:</h6>
                <p style='color: #E5E7EB; font-size: 0.95rem; margin-bottom: 1rem;'>{desc}</p>
                <h6 style='color: #34D399; margin-bottom: 0.5rem;'>Clinical Precautions & Actions:</h6>
                <ul style='margin: 0; padding-left: 1.2rem; color: #E5E7EB; font-size: 0.95rem;'>
                    {"".join(f"<li>{p.capitalize()}</li>" for p in precs) if precs else "<li>No precaution actions recorded.</li>"}
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
    with tab2:
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.markdown("##### Target Class (Disease) Distribution")
            disease_counts = data_res["df_clean"]["Disease"].value_counts().reset_index()
            disease_counts.columns = ["Disease", "Count"]
            fig_dis = px.bar(
                disease_counts, x="Count", y="Disease", orientation="h",
                color="Count", color_continuous_scale="blues",
                height=500
            )
            fig_dis.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#E5E7EB", margin=dict(l=0, r=0, t=20, b=0)
            )
            st.plotly_chart(fig_dis, use_container_width=True)
            
        with col_d2:
            st.markdown("##### Top 20 Most Prevalent Symptoms")
            # Calculate symptom frequencies
            symptom_freqs = {}
            for col in [c for c in data_res["df_clean"].columns if c.startswith("Symptom_")]:
                for val in data_res["df_clean"][col]:
                    if val != "__none__":
                        symptom_freqs[val] = symptom_freqs.get(val, 0) + 1
            sympt_df = pd.DataFrame(list(symptom_freqs.items()), columns=["Symptom", "Count"]).sort_values("Count", ascending=False).head(20)
            
            fig_sym = px.bar(
                sympt_df, x="Count", y="Symptom", orientation="h",
                color="Count", color_continuous_scale="greens",
                height=500
            )
            fig_sym.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#E5E7EB", margin=dict(l=0, r=0, t=20, b=0)
            )
            st.plotly_chart(fig_sym, use_container_width=True)
            
    with tab3:
        st.markdown("##### 🔬 Interactive Symptom Co-occurrence Network Visualisation")
        st.markdown("This graph models how symptoms co-occur in patients. Connected symptoms were active inside the same patient diagnostic profile. Size indicates connection density, and color displays clinical severity weight.")
        
        # Build clean spring layout for top 30 symptoms
        top_sympts = sorted(symptom_freqs, key=symptom_freqs.get, reverse=True)[:35]
        
        G = nx.Graph()
        for s in top_sympts:
            G.add_node(s, weight=data_res["severity_dict"].get(s, 1), size=symptom_freqs[s])
            
        for _, row in data_res["df_clean"].iterrows():
            row_sympts = [row[c] for c in data_res["df_clean"].columns if c.startswith("Symptom_")]
            row_sympts = [s for s in row_sympts if s in top_sympts]
            for i, s1 in enumerate(row_sympts):
                for s2 in row_sympts[i+1:]:
                    if G.has_edge(s1, s2):
                        G[s1][s2]['weight'] += 1
                    else:
                        G.add_edge(s1, s2, weight=1)
                        
        pos = nx.spring_layout(G, dim=3, seed=42, k=0.35)
        
        # Draw edges
        edge_x = []
        edge_y = []
        edge_z = []
        for edge in G.edges():
            x0, y0, z0 = pos[edge[0]]
            x1, y1, z1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_z.extend([z0, z1, None])
            
        edge_trace = go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z,
            line=dict(width=1.5, color='rgba(156, 163, 175, 0.4)'),
            hoverinfo='none',
            mode='lines'
        )
        
        # Draw nodes
        node_x = []
        node_y = []
        node_z = []
        node_text = []
        node_color = []
        node_size = []
        
        for node in G.nodes():
            x, y, z = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_z.append(z)
            node_text.append(f"Symptom: {node}<br>Severity weight: {G.nodes[node]['weight']}<br>Prevalence: {G.nodes[node]['size']}")
            node_color.append(G.nodes[node]['weight'])
            node_size.append(5 + 10 * (G.nodes[node]['size'] / max(symptom_freqs.values())))
            
        node_trace = go.Scatter3d(
            x=node_x, y=node_y, z=node_z,
            mode='markers+text',
            text=[n.replace('_', ' ') for n in G.nodes()],
            textposition="top center",
            hoverinfo='text',
            hovertext=node_text,
            marker=dict(
                showscale=True,
                colorscale='Viridis',
                reversescale=True,
                color=node_color,
                size=node_size,
                colorbar=dict(
                    title='Severity',
                    thickness=15,
                    xanchor='left'
                ),
                line_width=0.5,
                line_color='white'
            )
        )
        
        fig = go.Figure(data=[edge_trace, node_trace],
                     layout=go.Layout(
                        showlegend=False,
                        hovermode='closest',
                        margin=dict(b=0,l=0,r=0,t=0),
                        scene=dict(
                            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, backgroundcolor="rgba(0,0,0,0)", showaxeslabels=False),
                            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, backgroundcolor="rgba(0,0,0,0)", showaxeslabels=False),
                            zaxis=dict(showgrid=False, zeroline=False, showticklabels=False, backgroundcolor="rgba(0,0,0,0)", showaxeslabels=False),
                            bgcolor="rgba(0,0,0,0)"
                        ),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=600
                    )
        )
        st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# PAGE 2: CLASSICAL SEARCH AGENT ARENA
# ==============================================================================
elif menu_choice == "🔍 2. Search Agent Arena":
    st.markdown("### 🔍 Phase 2: Agent Exploration & Search Path Arena")
    
    agent = AIAgent(data_res["symptom_graph"])
    symptoms_list = sorted(list(data_res["symptom_graph"].keys()))
    
    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        start_sym = st.selectbox("Select Start State Node (Symptom):", symptoms_list, index=symptoms_list.index("itching") if "itching" in symptoms_list else 0)
    with col_sel2:
        goal_sym = st.selectbox("Select Target Goal State (Symptom):", symptoms_list, index=symptoms_list.index("fatigue") if "fatigue" in symptoms_list else 0)
        
    st.markdown("<div class='glow-divider' style='margin: 0.5rem 0;'></div>", unsafe_allow_html=True)
    
    tab_agents, tab_local, tab_adversarial = st.tabs(["📊 Classical Search Benchmarking", "⛰️ Beyond Classical (Local Search)", "⚔️ Adversarial Search Simulation"])
    
    with tab_agents:
        st.markdown("#### Side-by-Side Search Algorithms Performance")
        
        # Select parameters
        with st.expander("Configure Classical Parameters"):
            limit_val = st.slider("Depth Limited Search Limit:", 1, 20, 5)
            ids_max_depth = st.slider("Iterative Deepening Max Depth:", 1, 30, 15)
            
        # Run searches
        # 1. BFS
        bfs_path, bfs_explored = breadth_first_search(agent, start_sym, goal_sym)
        # 2. DFS
        dfs_path, dfs_explored = depth_first_search(agent, start_sym, goal_sym)
        # 3. DLS
        dls_path, dls_explored = depth_limited_search(agent, start_sym, goal_sym, limit_val)
        # 4. IDS
        ids_path, ids_explored = iterative_deepening_search(agent, start_sym, goal_sym, ids_max_depth)
        # 5. UCS
        ucs_path, ucs_cost, ucs_explored = uniform_cost_search(agent, start_sym, goal_sym, data_res["severity_dict"])
        # 6. Best-First (Greedy)
        greedy_path, greedy_explored = best_first_search(agent, start_sym, goal_sym)
        # 7. A*
        astar_path, astar_cost, astar_explored = a_star_search(agent, start_sym, goal_sym, data_res["severity_dict"])
        
        # Display comparison table
        results_list = [
            {"Algorithm": "BFS", "Path Found": bfs_path, "Nodes Explored": bfs_explored, "Path Length": len(bfs_path) if bfs_path else 0, "Optimal?": "Yes"},
            {"Algorithm": "DFS", "Path Found": dfs_path, "Nodes Explored": dfs_explored, "Path Length": len(dfs_path) if dfs_path else 0, "Optimal?": "No"},
            {"Algorithm": f"DLS (Limit={limit_val})", "Path Found": dls_path, "Nodes Explored": dls_explored, "Path Length": len(dls_path) if dls_path else 0, "Optimal?": "No"},
            {"Algorithm": "Iterative Deepening (IDS)", "Path Found": ids_path, "Nodes Explored": ids_explored, "Path Length": len(ids_path) if ids_path else 0, "Optimal?": "Yes"},
            {"Algorithm": "Uniform Cost Search (UCS)", "Path Found": ucs_path, "Nodes Explored": ucs_explored, "Path Length": len(ucs_path) if ucs_path else 0, "Optimal?": "Yes (Cost)"},
            {"Algorithm": "Greedy Best-First", "Path Found": greedy_path, "Nodes Explored": greedy_explored, "Path Length": len(greedy_path) if greedy_path else 0, "Optimal?": "No"},
            {"Algorithm": "A* Search", "Path Found": astar_path, "Nodes Explored": astar_explored, "Path Length": len(astar_path) if astar_path else 0, "Optimal?": "Yes (Cost)"}
        ]
        
        display_df = pd.DataFrame(results_list)
        
        def render_path_arrow(path):
            if not path:
                return "❌ No Path Found"
            return " ➔ ".join(path)
            
        display_df["Rendered Path"] = display_df["Path Found"].apply(render_path_arrow)
        st.dataframe(display_df.drop("Path Found", axis=1), use_container_width=True)
        
        # Explored nodes chart
        fig_explore = px.bar(
            display_df, x="Algorithm", y="Nodes Explored",
            title="Nodes Explored (Fewer is generally more efficient)",
            color="Nodes Explored", color_continuous_scale="reds"
        )
        fig_explore.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E5E7EB")
        st.plotly_chart(fig_explore, use_container_width=True)
        
    with tab_local:
        st.markdown("#### Beyond Classical Optimization & Local Searching")
        st.markdown("Local search algorithms focus on climbing the 'Symptom Severity Height' to find global peaks (symptoms with high clinical severity).")
        
        col_loc1, col_loc2 = st.columns([1, 2])
        
        with col_loc1:
            st.markdown("##### Configuration Parameters")
            sa_temp = st.slider("Simulated Annealing Temp:", 10, 500, 100)
            sa_cool = st.slider("Cooling Rate:", 0.80, 0.99, 0.95, 0.01)
            beam_k = st.slider("Local Beam Search size k:", 1, 10, 3)
            
            run_btn = st.button("🚀 Execute Local Optimization")
            
        with col_loc2:
            if run_btn:
                # 1. Hill climbing (restarts to find optimums)
                st.markdown("##### ⛰️ Hill Climbing Random Restarts (10 Runs)")
                global_max_sev = max(data_res["severity_dict"].values())
                opt_count = 0
                hc_records = []
                for i in range(1, 11):
                    fin_state, sev, path = hill_climbing(agent, data_res["severity_dict"])
                    status = "GLOBAL OPTIMUM (Max Severity)" if sev == global_max_sev else "LOCAL OPTIMUM"
                    if sev == global_max_sev:
                        opt_count += 1
                    hc_records.append({"Run": i, "Final State": fin_state, "Severity": sev, "Status": status, "Path taken": " ➔ ".join(path[:4]) + "..."})
                
                st.dataframe(pd.DataFrame(hc_records), use_container_width=True)
                st.markdown(f"**Hill Climbing Global Success Rate:** `{opt_count*10:.1f}%` (Reached global max severity of {global_max_sev} in {opt_count}/10 runs)")
                
                st.markdown("<div class='glow-divider'></div>", unsafe_allow_html=True)
                
                # 2. Simulated Annealing
                st.markdown("##### 🌡️ Simulated Annealing Search Curve")
                sa_state, sa_sev, sa_path, sa_temp_hist, sa_sev_hist = simulated_annealing(
                    agent, data_res["severity_dict"], start_temp=sa_temp, cooling_rate=sa_cool
                )
                
                fig_sa = go.Figure()
                fig_sa.add_trace(go.Scatter(y=sa_sev_hist, mode='lines+markers', name='Severity Value', line=dict(color='#F59E0B')))
                fig_sa.add_trace(go.Scatter(y=[t / sa_temp * global_max_sev for t in sa_temp_hist], mode='lines', name='Temperature (Scaled)', line=dict(dash='dash', color='#60A5FA')))
                fig_sa.update_layout(
                    title="Simulated Annealing exploration path over cooling epochs",
                    xaxis_title="Step", yaxis_title="Symptom Weight / Severity Scale",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E5E7EB"
                )
                st.plotly_chart(fig_sa, use_container_width=True)
                st.markdown(f"**Annealing Final Peak**: `{sa_state}` (Severity weight: `{sa_sev}`) reached in `{len(sa_path)}` steps.")
                
                st.markdown("<div class='glow-divider'></div>", unsafe_allow_html=True)
                
                # 3. Local Beam Search
                st.markdown(f"##### 🎚️ Local Beam Search (k={beam_k})")
                beam_state, beam_sev, beam_steps, beam_hist = local_beam_search(agent, data_res["severity_dict"], k=beam_k)
                st.write(f"**Beam Final Best Symptom**: `{beam_state}` (Severity: `{beam_sev}`) found in `{beam_steps}` multi-beam epochs.")
                
                for idx, states in enumerate(beam_hist):
                    st.write(f"  *Epoch {idx:2d} Active Beam:* " + ", ".join(f"`{s}` ({data_res['severity_dict'].get(s, 0)})" for s in states))
            else:
                st.info("Click 'Execute Local Optimization' to run stochastic agents.")
                
    with tab_adversarial:
        st.markdown("#### ⚔️ Minimax vs Alpha-Beta Pruning Duel")
        st.markdown("Models a hypothetical adversarial symptom search. We compute minimax score evaluating severity nodes, comparing plain evaluation vs alpha-beta pruning.")
        
        adv_col1, adv_col2 = st.columns([1, 2])
        with adv_col1:
            st.markdown("##### Adversarial Controls")
            adv_depth = st.slider("Adversarial Tree Depth Limit:", 1, 5, 4)
            trigger_duel = st.button("⚔️ Trigger Adversarial Duel")
            
        with adv_col2:
            if trigger_duel:
                ct = {'minimax_nodes': 0, 'ab_nodes': 0}
                m_score = minimax(start_sym, adv_depth, True, agent, data_res["severity_dict"], ct)
                ab_score = alpha_beta(start_sym, adv_depth, -math.inf, math.inf, True, agent, data_res["severity_dict"], ct)
                
                st.markdown("##### Simulation Duel Statistics")
                
                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.markdown(f"""
                    <div class='glass-card' style='text-align: center; border-bottom: 4px solid #DC2626;'>
                        <span style='color: #9CA3AF;'>Plain Minimax Evaluated</span>
                        <h2 style='color: #F87171; font-weight: 800; margin: 0.5rem 0;'>{ct['minimax_nodes']:,}</h2>
                        <p style='color: #9CA3AF; font-size: 0.8rem;'>Total leaf nodes explored</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col_m2:
                    pruned = ct['minimax_nodes'] - ct['ab_nodes']
                    pruned_pct = (pruned / ct['minimax_nodes'] * 100) if ct['minimax_nodes'] > 0 else 0
                    st.markdown(f"""
                    <div class='glass-card' style='text-align: center; border-bottom: 4px solid #059669;'>
                        <span style='color: #9CA3AF;'>Alpha-Beta Pruned Evaluated</span>
                        <h2 style='color: #34D399; font-weight: 800; margin: 0.5rem 0;'>{ct['ab_nodes']:,}</h2>
                        <p style='color: #34D399; font-weight: bold; font-size: 0.85rem; margin: 0;'>Pruned {pruned:,} nodes ({pruned_pct:.2f}%)</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown(f"**Adversarial Decision Game Score:** `{ab_score}` (Both returned identical optimal score of `{m_score}`).")
            else:
                st.info("Trigger the Duel button to compile adversarial tree counts.")


# ==============================================================================
# PAGE 3: CSP SYMPTOM SOLVER
# ==============================================================================
elif menu_choice == "🧩 3. CSP Symptom Solver":
    st.markdown("### 🧩 Phase 3: Constraint Satisfaction Symptom Slot-Filling Solver")
    
    st.markdown("Diagnosing diseases by filling 4 symptom slots (`Symptom_1` to `Symptom_4`) from 131 symptoms under strict unary and binary constraints:")
    st.markdown(r"1. **Unique**: Slots must have non-duplicate values. | 2. **Target Disease Match**: Must be valid symptoms for target disease. | 3. **Severity Weight**: Symptoms must have weights. | 4. **Min Severity**: At least one symptom slot $\ge 3$. | 5. **Slot Ordering**: `Symptom_1` Weight $\le$ `Symptom_2` Weight.")
    
    target_dis = st.selectbox("Select Target Clinical Class (Disease) to solve for:", data_res["all_diseases"])
    
    st.markdown("<div class='glow-divider' style='margin: 0.5rem 0;'></div>", unsafe_allow_html=True)
    
    # Extract domains
    disease_syms = data_res["disease_symptoms"].get(target_dis, set())
    valid_syms = [s for s in disease_syms if s in data_res["severity_dict"]]
    
    VARIABLES = ['Symptom_1', 'Symptom_2', 'Symptom_3', 'Symptom_4']
    
    col_d1, col_d2 = st.columns([1, 2])
    with col_d1:
        st.markdown("##### CSP Domain Explorer")
        st.write(f"**Target Disease**: `{target_dis}`")
        st.write(f"**Domain count**: `{len(valid_syms)}` unique target symptoms")
        st.write(" **Domain Pool values:**")
        st.write(", ".join(f"`{s}` (wt={data_res['severity_dict'].get(s)})" for s in valid_syms))
        
        st.markdown("<div class='glow-divider'></div>", unsafe_allow_html=True)
        run_csp = st.button("🧩 Execute Constraint Propagation & Solvers")
        
    with col_d2:
        if run_csp:
            # Domain reduction step
            csp_domains = {var: list(valid_syms) for var in VARIABLES}
            domains_after_ac3 = copy.deepcopy(csp_domains)
            for var in VARIABLES:
                domains_after_ac3[var] = [s for s in domains_after_ac3[var] if is_valid_value(s, data_res["severity_dict"], data_res["disease_symptoms"], target_dis)]
            
            # AC3
            ac3_result = ac3(domains_after_ac3, VARIABLES, data_res["severity_dict"])
            
            st.markdown("##### 🔬 AC-3 Constraint Propagation Domain Reductions")
            ac3_records = []
            for var in VARIABLES:
                before_s = len(csp_domains[var])
                after_s = len(domains_after_ac3[var])
                ac3_records.append({"Variable": var, "Original Domain Size": before_s, "Reduced Domain Size (AC-3)": after_s, "Reduced Domain Values": ", ".join(domains_after_ac3[var])})
            st.dataframe(pd.DataFrame(ac3_records), use_container_width=True)
            st.write(f"**AC-3 Arc Consistency status:** " + ("✅ Checked OK" if ac3_result else "❌ Domain Wipeout!"))
            
            st.markdown("<div class='glow-divider'></div>", unsafe_allow_html=True)
            
            # Run Solvers
            st.markdown("##### ⚙️ Backtracking Search Benchmark Results")
            
            stats_basic = {'backtracks': 0}
            sol_basic = basic_backtracking({}, copy.deepcopy(domains_after_ac3), VARIABLES, data_res["severity_dict"], stats_basic)
            
            stats_fc = {'backtracks': 0}
            sol_fc = backtracking_with_fc({}, copy.deepcopy(domains_after_ac3), VARIABLES, data_res["severity_dict"], stats_fc)
            
            stats_mrv = {'backtracks': 0}
            sol_mrv = backtracking_with_mrv({}, copy.deepcopy(domains_after_ac3), VARIABLES, data_res["severity_dict"], stats_mrv)
            
            # Render Solutions
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                st.markdown("**Backtracking MRV Found Solution:**")
                if sol_mrv:
                    for k, val in sol_mrv.items():
                        st.markdown(f" * `{k}` = `{val}` (Severity Weight: `{data_res['severity_dict'].get(val)}`)")
                else:
                    st.write("❌ No consistent complete assignment exists.")
                    
            with col_s2:
                # Plotly Chart comparing backtracks
                csp_df = pd.DataFrame([
                    {"Algorithm": "Basic Backtracking", "Backtracks": stats_basic["backtracks"]},
                    {"Algorithm": "Forward Checking", "Backtracks": stats_fc["backtracks"]},
                    {"Algorithm": "MRV Heuristic", "Backtracks": stats_mrv["backtracks"]}
                ])
                fig_csp = px.bar(
                    csp_df, x="Algorithm", y="Backtracks",
                    title="Backtrack Counts (Smaller is highly efficient)",
                    color="Backtracks", color_continuous_scale="blues"
                )
                fig_csp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E5E7EB", height=280)
                st.plotly_chart(fig_csp, use_container_width=True)
                
            st.markdown("<div class='glow-divider'></div>", unsafe_allow_html=True)
            
            # Local Search Min conflicts
            st.markdown("##### 💥 Local Search: Min-Conflicts Solver")
            mc_sol, mc_hist = min_conflicts(VARIABLES, copy.deepcopy(domains_after_ac3), data_res["severity_dict"], data_res["disease_symptoms"], target_dis, max_iterations=100)
            
            col_mc1, col_mc2 = st.columns(2)
            with col_mc1:
                st.markdown("**Min-Conflicts Solver State:**")
                for k, val in mc_sol.items():
                    st.markdown(f" * `{k}` = `{val}` (Severity: `{data_res['severity_dict'].get(val)}`)")
                st.markdown(f"**Final conflict count**: `{mc_hist[-1]}` violations.")
                
            with col_mc2:
                fig_mc = px.line(
                    y=mc_hist, title="Conflicts (Violations) Convergence Over Iterations",
                    labels={"x": "Iteration step", "y": "Violations count"}
                )
                fig_mc.update_traces(line=dict(color='#EF4444', width=3))
                fig_mc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E5E7EB", height=280)
                st.plotly_chart(fig_mc, use_container_width=True)
        else:
            st.info("Trigger the Solvers execution button to run CSP algorithms.")


# ==============================================================================
# PAGE 4: ML CLUSTERING & CLASSIFIERS
# ==============================================================================
elif menu_choice == "🤖 4. ML Clustering & Classifiers":
    st.markdown("### 🤖 Phase 4 & 5: Unsupervised Clustering & Custom Classifiers Workbench")
    st.markdown("Evaluating custom Machine Learning algorithms written from scratch, running on patient symptom datasets.")
    
    tab_cluster, tab_binary = st.tabs(["🧬 Unsupervised Clustering Studio", "🎯 Custom Linear Classifier Playground"])
    
    with tab_cluster:
        st.markdown("#### Unsupervised Clustering Studio")
        st.markdown("Clusters patient symptom profiles without labels, using K-Means and K-Medoids, and evaluates cluster purity compared to true clinical classes.")
        
        col_c1, col_c2 = st.columns([1, 2])
        with col_c1:
            st.markdown("##### Clustering Configuration")
            k_val = st.slider("Select k Clusters:", 2, 10, 5)
            max_c_iters = st.slider("Max Clustering Iterations:", 10, 100, 50)
            
            run_kmeans = st.button("🤖 Run K-Means & K-Medoids Clustering")
            
        with col_c2:
            if run_kmeans:
                # 1. K-Means
                with st.spinner("Executing K-Means from scratch..."):
                    km_lbls, km_cents, km_inertia, km_iters = kmeans(data_res["X_all"], k=k_val, max_iters=max_c_iters)
                    km_purity = cluster_purity(data_res["y_all"], km_lbls)
                    
                # 2. K-Medoids (subsample to remain fast and responsive)
                with st.spinner("Executing K-Medoids from scratch on subsample..."):
                    sub_size = min(400, len(data_res["X_all"]))
                    rng = np.random.default_rng(42)
                    sub_idx = rng.choice(len(data_res["X_all"]), size=sub_size, replace=False)
                    X_sub = data_res["X_all"][sub_idx]
                    y_sub = data_res["y_all"][sub_idx]
                    
                    kmed_lbls, kmed_medoids, kmed_cost = kmedoids(X_sub, k=k_val, max_iters=25)
                    kmed_purity = cluster_purity(y_sub, kmed_lbls)
                    
                col_mc1, col_mc2 = st.columns(2)
                with col_mc1:
                    st.markdown(f"""
                    <div class='glass-card' style='border-left: 5px solid #2563EB;'>
                        <span style='color: #9CA3AF; font-size: 0.9rem;'>K-Means Cluster Purity</span>
                        <h2 style='color: #60A5FA; font-weight: 800; margin: 0.2rem 0;'>{km_purity*100:.2f}%</h2>
                        <p style='color: #9CA3AF; font-size: 0.8rem; margin: 0;'>Inertia: {km_inertia:.2f} | Iters: {km_iters}</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col_mc2:
                    st.markdown(f"""
                    <div class='glass-card' style='border-left: 5px solid #059669;'>
                        <span style='color: #9CA3AF; font-size: 0.9rem;'>K-Medoids Purity (Sample)</span>
                        <h2 style='color: #34D399; font-weight: 800; margin: 0.2rem 0;'>{kmed_purity*100:.2f}%</h2>
                        <p style='color: #9CA3AF; font-size: 0.8rem; margin: 0;'>Total Cost: {kmed_cost:.2f}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                # Dominant classes breakdown for K-Means
                st.markdown("##### Cluster Dominant Disease Breakdown:")
                df_km = pd.DataFrame({'Cluster': km_lbls, 'True_Label': data_res["y_all"]})
                km_records = []
                for cid in sorted(df_km['Cluster'].unique()):
                    sub = df_km[df_km['Cluster'] == cid]
                    top = sub['True_Label'].mode()[0]
                    pct = (sub['True_Label'] == top).sum() / len(sub) * 100
                    name = data_res["label_encoder"].inverse_transform([top])[0]
                    km_records.append({"Cluster ID": cid, "Dominant Disease Class": name, "Cluster Size": len(sub), "Dominant Class Purity (%)": f"{pct:.2f}%"})
                st.dataframe(pd.DataFrame(km_records), use_container_width=True)
                
                st.markdown("<div class='glow-divider'></div>", unsafe_allow_html=True)
                st.markdown("##### 🌌 3D Cluster Visualisation (PCA Projection)")
                from sklearn.decomposition import PCA
                pca = PCA(n_components=3, random_state=42)
                X_pca = pca.fit_transform(data_res["X_all"])
                
                df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2", "PC3"])
                df_pca["Cluster"] = [f"Cluster {c}" for c in km_lbls]
                
                fig_pca = px.scatter_3d(
                    df_pca, x="PC1", y="PC2", z="PC3",
                    color="Cluster", opacity=0.8,
                    title="K-Means Clusters in 3D Symptom Space",
                    color_discrete_sequence=px.colors.qualitative.Bold
                )
                fig_pca.update_traces(marker=dict(size=4, line=dict(width=0.5, color='White')))
                fig_pca.update_layout(
                    scene=dict(
                        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, backgroundcolor="rgba(0,0,0,0)", title=""),
                        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, backgroundcolor="rgba(0,0,0,0)", title=""),
                        zaxis=dict(showgrid=False, zeroline=False, showticklabels=False, backgroundcolor="rgba(0,0,0,0)", title=""),
                        bgcolor="rgba(0,0,0,0)"
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#E5E7EB",
                    margin=dict(l=0, r=0, t=30, b=0),
                    height=600
                )
                st.plotly_chart(fig_pca, use_container_width=True)
                
                # Elbow plot logic
                st.markdown("##### 📐 Elbow Plot (Inertia Analysis)")
                # Calculate inertia over values
                elbow_range = range(1, 8)
                elbow_inertias = []
                for ek in elbow_range:
                    _, _, e_inertia, _ = kmeans(data_res["X_all"], ek, max_iters=20)
                    elbow_inertias.append(e_inertia)
                    
                fig_elb = px.line(
                    x=list(elbow_range), y=elbow_inertias, markers=True,
                    title="K-Means Elbow Curve (WCSS vs k)",
                    labels={"x": "Number of Clusters (k)", "y": "WCSS (Inertia)"}
                )
                fig_elb.update_traces(line=dict(color='#3B82F6', width=3))
                fig_elb.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E5E7EB")
                st.plotly_chart(fig_elb, use_container_width=True)
            else:
                st.info("Click 'Run K-Means & K-Medoids Clustering' to perform unsupervised learning.")
                
    with tab_binary:
        st.markdown("#### Custom Binary Classifier Playground")
        st.markdown("Trains step-based **Perceptron** and linear **Delta Rule (Widrow-Hoff)** models from scratch, comparing binary classification convergence.")
        
        col_b1, col_b2 = st.columns([1, 2])
        with col_b1:
            st.markdown("##### Binary Problem Setup")
            bin_target = st.selectbox("Select Disease Class (One-vs-Rest target):", data_res["all_diseases"], index=data_res["all_diseases"].index("Fungal infection") if "Fungal infection" in data_res["all_diseases"] else 0)
            
            bin_lr = st.slider("Learning Rate:", 0.001, 0.5, 0.01, 0.001)
            bin_epochs = st.slider("Training Epochs:", 10, 200, 50)
            
            st.markdown("<div class='glow-divider'></div>", unsafe_allow_html=True)
            train_bin = st.button("🎯 Train Binary Models")
            
        with col_b2:
            if train_bin:
                from sklearn.model_selection import train_test_split
                
                # Setup target binary vectors
                tgt_enc = data_res["label_encoder"].transform([bin_target])[0]
                y_bin = (data_res["y_all"] == tgt_enc).astype(int)
                
                X_tr, X_ts, y_tr, y_ts = train_test_split(
                    data_res["X_all"], y_bin, test_size=0.2, random_state=42, stratify=y_bin
                )
                
                perceptron_model = Perceptron(learning_rate=bin_lr, n_epochs=bin_epochs)
                delta_model = DeltaRule(learning_rate=bin_lr, n_epochs=bin_epochs)
                
                # Fit live updates
                per_accs = []
                del_mses = []
                
                def p_callback(epoch, acc):
                    per_accs.append(acc)
                def d_callback(epoch, mse):
                    del_mses.append(mse)
                    
                with st.spinner("Training Perceptron..."):
                    perceptron_model.fit(X_tr, y_tr, callback=p_callback)
                with st.spinner("Training Widrow-Hoff Delta Rule..."):
                    delta_model.fit(X_tr, y_tr, callback=d_callback)
                    
                # Cache models
                st.session_state['perceptron_model'] = perceptron_model
                st.session_state['delta_model'] = delta_model
                
                # Predictions
                p_test_preds = perceptron_model.predict(X_ts)
                p_test_acc = np.mean(p_test_preds == y_ts)
                
                d_test_preds = (delta_model.predict(X_ts) >= 0.5).astype(int)
                d_test_acc = np.mean(d_test_preds == y_ts)
                
                col_br1, col_br2 = st.columns(2)
                with col_br1:
                    st.markdown(f"""
                    <div class='glass-card' style='border-left: 5px solid #3B82F6;'>
                        <span style='color: #9CA3AF;'>Perceptron Test Accuracy</span>
                        <h2 style='color: #60A5FA; font-weight: 800; margin: 0.2rem 0;'>{p_test_acc*100:.2f}%</h2>
                        <p style='color: #9CA3AF; font-size: 0.8rem; margin: 0;'>Final epoch accuracy</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col_br2:
                    st.markdown(f"""
                    <div class='glass-card' style='border-left: 5px solid #F59E0B;'>
                        <span style='color: #9CA3AF;'>Delta Rule Test Accuracy</span>
                        <h2 style='color: #FBBF24; font-weight: 800; margin: 0.2rem 0;'>{d_test_acc*100:.2f}%</h2>
                        <p style='color: #9CA3AF; font-size: 0.8rem; margin: 0;'>At classification threshold 0.5</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                # Plot training curves side-by-side
                fig_curves = go.Figure()
                fig_curves.add_trace(go.Scatter(y=per_accs, mode='lines', name='Perceptron Accuracy', line=dict(color='#3B82F6', width=2.5)))
                fig_curves.add_trace(go.Scatter(y=del_mses, mode='lines', name='Delta Rule MSE Loss', line=dict(color='#F59E0B', width=2.5)))
                fig_curves.update_layout(
                    title="Training Convergence Profile",
                    xaxis_title="Epochs", yaxis_title="Metric Value",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E5E7EB"
                )
                st.plotly_chart(fig_curves, use_container_width=True)
            else:
                st.info("Click 'Train Binary Models' to evaluate linear separation.")


# ==============================================================================
# PAGE 5: DEEP LEARNING MLP STUDIO
# ==============================================================================
elif menu_choice == "🧠 5. Deep Learning MLP Studio":
    st.markdown("### 🧠 Phase 5: Multi-Class Deep Learning MLP Studio")
    st.markdown("Trains a from-scratch **Multi-Layer Perceptron (MLP)** with Backpropagation, He initialization, Adam optimizer, Mini-batch scaling, and Dropout regularisation.")
    
    tab_train, tab_infer = st.tabs(["🚀 MLP Live Model Trainer", "🩺 Interactive Diagnostic Clinic"])
    
    with tab_train:
        col_t1, col_t2 = st.columns([1, 2])
        
        with col_t1:
            st.markdown("##### Neural Network Hyperparameters")
            mlp_lr = st.slider("Initial Learning Rate:", 0.0001, 0.01, 0.001, 0.0001)
            mlp_epochs = st.slider("Training Epoch Count:", 10, 500, 100, 10)
            mlp_batch = st.slider("Batch Size:", 16, 256, 64, 16)
            mlp_dropout = st.slider("Dropout Regularisation Rate:", 0.0, 0.5, 0.3, 0.05)
            
            mlp_hidden_input = st.text_input("Hidden Layer Dimensions (comma separated):", "128, 64, 32")
            try:
                mlp_hiddens = [int(h.strip()) for h in mlp_hidden_input.split(",")]
            except:
                st.warning("Invalid dimensions format. Using default: `128, 64, 32`.")
                mlp_hiddens = [128, 64, 32]
                
            st.markdown("<div class='glow-divider'></div>", unsafe_allow_html=True)
            train_mlp_btn = st.button("🧠 Train Multi-Class MLP")
            
        with col_t2:
            if train_mlp_btn:
                from sklearn.model_selection import train_test_split
                from sklearn.metrics import classification_report
                
                # Split multiclass
                X_tr, X_ts, y_tr, y_ts = train_test_split(
                    data_res["X_all"], data_res["y_all"], test_size=0.2, random_state=42, stratify=data_res["y_all"]
                )
                
                mlp_model = MLP(
                    input_size=X_tr.shape[1],
                    hidden_sizes=mlp_hiddens,
                    output_size=len(data_res["all_diseases"]),
                    seed=42
                )
                
                # Live plotting setup
                progress_bar = st.progress(0.0)
                status_txt = st.empty()
                chart_placeholder = st.empty()
                
                live_loss = []
                live_tr_acc = []
                live_val_acc = []
                live_epochs = []
                
                def live_epoch_cb(epoch, loss, tr_acc, val_acc):
                    live_epochs.append(epoch)
                    live_loss.append(loss)
                    live_tr_acc.append(tr_acc)
                    live_val_acc.append(val_acc)
                    
                    # Update progress
                    pct = float(epoch) / float(mlp_epochs)
                    progress_bar.progress(pct)
                    status_txt.text(f"Training MLP... Epoch {epoch}/{mlp_epochs} | Loss: {loss:.4f} | Train Acc: {tr_acc*100:.1f}% | Test Acc: {val_acc*100:.1f}%")
                    
                    # Update line plot
                    if epoch % 5 == 0 or epoch == 1 or epoch == mlp_epochs:
                        fig_live = go.Figure()
                        fig_live.add_trace(go.Scatter(x=live_epochs, y=live_loss, mode='lines', name='Cross-Entropy Loss', line=dict(color='#F87171')))
                        fig_live.add_trace(go.Scatter(x=live_epochs, y=live_tr_acc, mode='lines', name='Train Accuracy', line=dict(color='#60A5FA')))
                        fig_live.add_trace(go.Scatter(x=live_epochs, y=live_val_acc, mode='lines', name='Test Accuracy', line=dict(color='#34D399')))
                        fig_live.update_layout(
                            title="Live MLP Training Metrics",
                            xaxis_title="Epochs", yaxis_title="Metric Score",
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E5E7EB",
                            height=320, margin=dict(l=0, r=0, t=30, b=0)
                        )
                        chart_placeholder.plotly_chart(fig_live, use_container_width=True)

                with st.spinner("Fitting Deep MLP from scratch..."):
                    mlp_model.fit(
                        X_tr, y_tr, X_ts, y_ts,
                        lr=mlp_lr, n_epochs=mlp_epochs, batch_size=mlp_batch,
                        dropout_rate=mlp_dropout, lr_decay=0.90, decay_every=50,
                        epoch_callback=live_epoch_cb
                    )
                
                # Save model to session
                st.session_state['mlp_model'] = mlp_model
                
                # Final evaluation
                y_pred = mlp_model.predict(X_ts)
                final_acc = np.mean(y_pred == y_ts)
                
                st.markdown(f"""
                <div class='glass-card' style='border-left: 5px solid #34D399; margin-top: 1rem;'>
                    <span style='color: #9CA3AF;'>Neural Network Training Completed Successfully</span>
                    <h2 style='color: #34D399; font-weight: 800; margin: 0.2rem 0;'>Final Model Accuracy: {final_acc*100:.2f}%</h2>
                    <p style='color: #9CA3AF; font-size: 0.85rem; margin: 0;'>The MLP has trained 100% from scratch without external libraries.</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Visual Plotly Confusion Matrix
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(y_ts, y_pred)
                
                fig_cm = px.imshow(
                    cm, text_auto=True,
                    x=data_res["all_diseases"], y=data_res["all_diseases"],
                    color_continuous_scale="blues",
                    title="MLP Diagnostic Predictions Confusion Matrix"
                )
                fig_cm.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#E5E7EB", height=700
                )
                st.plotly_chart(fig_cm, use_container_width=True)
            else:
                st.info("Setup network parameters and click 'Train Multi-Class MLP' to execute deep backpropagation.")
                
    with tab_infer:
        st.markdown("#### Interactive Diagnostic Questionnaire Clinic")
        
        # Rotating Glassmorphic Planet Core Orbit visual (Template 3)
        st.markdown("""
        <div style="display: flex; justify-content: center; align-items: center; padding: 2rem 0; margin-bottom: 1rem;">
            <div class="planet-container">
                <div class="orbit orbit-1"></div>
                <div class="orbit orbit-2"></div>
                <div class="planet-core"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Check if model has been trained, else auto-train quickly to prevent empty state!
        if st.session_state['mlp_model'] is None:
            st.warning("⚠️ No trained MLP model found in active session memory! Click the button below to train a standard network instantly.")
            auto_tr = st.button("⚡ Fast Auto-Train Default MLP Network (30 Epochs)")
            if auto_tr:
                with st.spinner("Auto-training standard model..."):
                    from sklearn.model_selection import train_test_split
                    X_tr, X_ts, y_tr, y_ts = train_test_split(
                        data_res["X_all"], data_res["y_all"], test_size=0.2, random_state=42, stratify=data_res["y_all"]
                    )
                    mlp_model = MLP(
                        input_size=X_tr.shape[1],
                        hidden_sizes=[128, 64, 32],
                        output_size=len(data_res["all_diseases"]),
                        seed=42
                    )
                    mlp_model.fit(
                        X_tr, y_tr, X_ts, y_ts,
                        lr=0.001, n_epochs=50, batch_size=64,
                        dropout_rate=0.3
                    )
                    st.session_state['mlp_model'] = mlp_model
                    st.success("✅ Neural Network ready for Diagnostics!")
                    st.rerun()
            st.stop()
            
        st.markdown("##### 🧬 Active Patient Symptom Check Questionnaire")
        selected_sympts = st.multiselect(
            "Select all symptoms currently observed:",
            sorted(data_res["feature_names"]),
            placeholder="Search and choose symptoms..."
        )
        
        diagnose_btn = st.button("🧪 Predict Diagnosis")
        
        if diagnose_btn:
            if not selected_sympts:
                st.warning("Please choose at least 1 symptom to perform diagnosis inference.")
                st.stop()
                
            # Construct patient vector
            patient_vec = np.zeros((1, len(data_res["feature_names"])))
            for sym in selected_sympts:
                idx = data_res["feature_names"].index(sym)
                patient_vec[0, idx] = 1.0
                
            # Perform inference forward pass
            pred_proba = st.session_state['mlp_model'].forward(patient_vec, training=False)[0]
            
            # Sort class probabilities
            top_indices = np.argsort(pred_proba)[::-1][:5]
            top_probs = pred_proba[top_indices]
            top_classes = data_res["label_encoder"].inverse_transform(top_indices)
            
            p_class = top_classes[0]
            p_conf = top_probs[0] * 100
            
            color_badge = "#10B981" if p_conf >= 75 else ("#F59E0B" if p_conf >= 40 else "#EF4444")
            
            # Output visual result card
            st.markdown(f"""
            <div class='glass-card' style='border-left: 6px solid {color_badge};'>
                <span style='color: #9CA3AF; text-transform: uppercase; font-size: 0.75rem; letter-spacing: 0.05rem;'>Predicted Diagnosis</span>
                <h1 style='color: #F3F4F6; margin: 0.2rem 0; font-weight: 800;'>{p_class}</h1>
                <span class='metric-badge' style='background-color: {color_badge}; font-size: 0.9rem; padding: 0.4rem 0.8rem;'>Confidence: {p_conf:.2f}%</span>
            </div>
            """, unsafe_allow_html=True)
            
            col_res1, col_res2 = st.columns([1, 1])
            with col_res1:
                st.markdown("##### 📊 Top 5 Probable Diseases:")
                chart_df = pd.DataFrame({"Disease": top_classes, "Probability (%)": top_probs * 100})
                
                fig_inf = px.bar(
                    chart_df, x="Probability (%)", y="Disease", orientation="h",
                    color="Probability (%)", color_continuous_scale="blues"
                )
                fig_inf.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#E5E7EB", margin=dict(l=0, r=0, t=10, b=0),
                    showlegend=False, coloraxis_showscale=False
                )
                st.plotly_chart(fig_inf, use_container_width=True)
                
            with col_res2:
                # Information
                desc = data_res["desc_dict"].get(p_class, "No description available.")
                precs = data_res["precaution_dict"].get(p_class, [])
                st.markdown(f"""
                <div class='glass-card'>
                    <h6 style='color: #60A5FA; margin-bottom: 0.5rem;'>Medical Description:</h6>
                    <p style='color: #E5E7EB; font-size: 0.95rem; margin-bottom: 1rem;'>{desc}</p>
                    <h6 style='color: #34D399; margin-bottom: 0.5rem;'>Clinical Precautions & Actions:</h6>
                    <ul style='margin: 0; padding-left: 1.2rem; color: #E5E7EB; font-size: 0.95rem;'>
                        {"".join(f"<li>{p.capitalize()}</li>" for p in precs) if precs else "<li>No precaution actions recorded.</li>"}
                    </ul>
                </div>
                """, unsafe_allow_html=True)
