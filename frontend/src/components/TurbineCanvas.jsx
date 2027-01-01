import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { temperatureToRgb } from "../utils/colormap";

export default function TurbineCanvas({
  meshData,
  fieldData,
  colorMode = "temperature",
  showWireframe,
  showCollocation,
  showSensors,
  autoRotate,
}) {
  const containerRef = useRef(null);
  const sceneRefs = useRef({});

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      45,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.05,
      50
    );
    camera.position.set(1.35, 0.85, 1.35);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 0.5, 0);

    const ambient = new THREE.AmbientLight(0xffffff, 0.65);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.0);
    keyLight.position.set(3, 4, 2);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.5);
    rimLight.position.set(-3, -1, -2);
    scene.add(ambient, keyLight, rimLight);

    const grid = new THREE.GridHelper(2.0, 16, 0x1e293b, 0x0f172a);
    scene.add(grid);

    const group = new THREE.Group();
    scene.add(group);
    sceneRefs.current = { scene, camera, renderer, controls, group };

    let rafId;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!container) return;
      camera.aspect = container.clientWidth / Math.max(container.clientHeight, 1);
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    window.addEventListener("resize", handleResize);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", handleResize);
      controls.dispose();
      renderer.dispose();
    };
  }, []);

  // Build / rebuild blade mesh geometry when meshData changes
  useEffect(() => {
    const { group } = sceneRefs.current;
    if (!group || !meshData) return;

    while (group.children.length > 0) {
      const child = group.children.pop();
      child.geometry?.dispose();
      child.material?.dispose();
    }

    // Remap physics coordinates (x, y, z-up) -> Three.js (x, z-up as y, -y)
    const raw = meshData.vertices;
    const positions = new Float32Array(raw.length);
    const colors = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i += 3) {
      positions[i] = raw[i];
      positions[i + 1] = raw[i + 2];
      positions[i + 2] = -raw[i + 1];
      colors[i] = 0.25;
      colors[i + 1] = 0.55;
      colors[i + 2] = 0.9;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.setIndex(meshData.faces);
    geometry.computeVertexNormals();

    const material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.18,
      side: THREE.DoubleSide,
    });
    const bladeMesh = new THREE.Mesh(geometry, material);
    bladeMesh.name = "bladeMesh";
    group.add(bladeMesh);

    const wireMaterial = new THREE.MeshBasicMaterial({
      color: 0xe2e8f0,
      wireframe: true,
      transparent: true,
      opacity: 0.18,
    });
    const wireMesh = new THREE.Mesh(geometry, wireMaterial);
    wireMesh.name = "wireMesh";
    wireMesh.visible = showWireframe;
    group.add(wireMesh);

    if (meshData.collocationPoints?.length) {
      const cRaw = meshData.collocationPoints;
      const cPos = new Float32Array(cRaw.length);
      for (let i = 0; i < cRaw.length; i += 3) {
        cPos[i] = cRaw[i];
        cPos[i + 1] = cRaw[i + 2];
        cPos[i + 2] = -cRaw[i + 1];
      }
      const cGeo = new THREE.BufferGeometry();
      cGeo.setAttribute("position", new THREE.BufferAttribute(cPos, 3));
      const cMat = new THREE.PointsMaterial({ color: 0x38bdf8, size: 0.016, transparent: true, opacity: 0.7 });
      const collocCloud = new THREE.Points(cGeo, cMat);
      collocCloud.name = "collocCloud";
      collocCloud.visible = showCollocation;
      group.add(collocCloud);
    }

    if (meshData.sensorPoints?.length) {
      const sRaw = meshData.sensorPoints;
      const sPos = new Float32Array(sRaw.length);
      for (let i = 0; i < sRaw.length; i += 3) {
        sPos[i] = sRaw[i];
        sPos[i + 1] = sRaw[i + 2];
        sPos[i + 2] = -sRaw[i + 1];
      }
      const sGeo = new THREE.BufferGeometry();
      sGeo.setAttribute("position", new THREE.BufferAttribute(sPos, 3));
      const sMat = new THREE.PointsMaterial({ color: 0xfacc15, size: 0.032 });
      const sensorCloud = new THREE.Points(sGeo, sMat);
      sensorCloud.name = "sensorCloud";
      sensorCloud.visible = showSensors;
      group.add(sensorCloud);
    }
  }, [meshData]);

  // Update vertex colors smoothly when temperature, stress, or error field changes
  useEffect(() => {
    const { group } = sceneRefs.current;
    if (!group || !fieldData?.temperatures) return;
    const bladeMesh = group.getObjectByName("bladeMesh");
    if (!bladeMesh) return;

    const colorAttr = bladeMesh.geometry.getAttribute("color");
    let scalars = fieldData.temperatures;
    let minVal = fieldData.minTemp;
    let maxVal = fieldData.maxTemp;

    if (colorMode === "stress" && fieldData.stresses) {
      scalars = fieldData.stresses;
      minVal = fieldData.minStress ?? 0;
      maxVal = fieldData.maxStress ?? 1;
    } else if (colorMode === "error" && fieldData.errors) {
      scalars = fieldData.errors;
      minVal = 0;
      maxVal = Math.max(fieldData.maxError ?? 1, 1e-3);
    }

    for (let i = 0; i < scalars.length && i < colorAttr.count; i++) {
      const [r, g, b] = temperatureToRgb(scalars[i], minVal, maxVal);
      colorAttr.setXYZ(i, r, g, b);
    }
    colorAttr.needsUpdate = true;
  }, [fieldData, colorMode]);

  // Toggle helper layers & auto-rotation
  useEffect(() => {
    const { group, controls } = sceneRefs.current;
    if (!group) return;
    const wire = group.getObjectByName("wireMesh");
    const colloc = group.getObjectByName("collocCloud");
    const sensors = group.getObjectByName("sensorCloud");
    if (wire) wire.visible = showWireframe;
    if (colloc) colloc.visible = showCollocation;
    if (sensors) sensors.visible = showSensors;
    if (controls) {
      controls.autoRotate = Boolean(autoRotate);
      controls.autoRotateSpeed = 1.4;
    }
  }, [showWireframe, showCollocation, showSensors, autoRotate]);

  return <div ref={containerRef} style={{ width: "100%", height: "100%" }} />;
}
