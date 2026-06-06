import re
import os

filepath = 'c:/Users/User/Desktop/AI_PROJECT/app.py'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Replace the DNA helix function with the Particle Network function
new_function = """        // --- 2A. BACKGROUND PARTICLE NETWORK INITIALIZATION ---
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
        };"""

# We use regex to find the `initBackgroundDna` function and replace it.
pattern = re.compile(r'// --- 2A\. BACKGROUND DNA HELIX INITIALIZATION ---.*?const initHeroSphere = \(\) => {', re.DOTALL)
new_content = pattern.sub(new_function + '\n        \n        // --- 2B. HERO 3D NEURAL NET SPHERE INITIALIZATION ---\n        const initHeroSphere = () => {', content)

# Now we need to update the calls:
new_content = new_content.replace("initBackgroundDna();", "initBackgroundParticles();")

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(new_content)

print("Replacement complete.")
