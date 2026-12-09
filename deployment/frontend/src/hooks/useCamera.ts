import { useCallback, useEffect, useRef, useState } from "react";
import type { RefObject } from "react";

export interface Camera {
  videoRef: RefObject<HTMLVideoElement>;
  active: boolean;
  starting: boolean;
  hasStream: boolean;
  fallback: boolean;
  error: string | null;
  devices: MediaDeviceInfo[];
  deviceId: string;
  start: () => void;
  stop: () => void;
  selectDevice: (id: string) => void;
}

export function useCamera(): Camera {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const activeRef = useRef(false);
  const deviceIdRef = useRef("");

  const [active, setActive] = useState(false);
  const [starting, setStarting] = useState(false);
  const [hasStream, setHasStream] = useState(false);
  const [fallback, setFallback] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState("");

  const stopTracks = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    const video = videoRef.current;
    if (video) video.srcObject = null;
    setHasStream(false);
  }, []);

  const begin = useCallback(async (preferredId?: string) => {
    setError(null);
    setStarting(true);
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("mediaDevices tidak tersedia");

      const constraints: MediaStreamConstraints = {
        audio: false,
        video: preferredId
          ? { deviceId: { exact: preferredId }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      if (!activeRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;

      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        try {
          await video.play();
        } catch {
          /* autoplay bisa ditahan browser; preview tetap tampil setelah interaksi */
        }
      }

      setHasStream(true);
      setFallback(false);

      try {
        const list = await navigator.mediaDevices.enumerateDevices();
        setDevices(list.filter((item) => item.kind === "videoinput"));
      } catch {
        setDevices([]);
      }
    } catch (caught) {
      setHasStream(false);
      setFallback(true);
      const denied =
        caught instanceof DOMException &&
        (caught.name === "NotAllowedError" ||
          caught.name === "SecurityError" ||
          caught.name === "PermissionDeniedError");
      setError(
        denied
          ? "Izin kamera ditolak. Aktifkan izin di browser, lalu muat ulang."
          : "Kamera tidak tersedia. Mode simulasi dipakai.",
      );
    } finally {
      setStarting(false);
    }
  }, []);

  const start = useCallback(() => {
    activeRef.current = true;
    setActive(true);
    setFallback(false);
    void begin(deviceIdRef.current || undefined);
  }, [begin]);

  const stop = useCallback(() => {
    activeRef.current = false;
    stopTracks();
    setActive(false);
    setFallback(false);
    setError(null);
  }, [stopTracks]);

  const selectDevice = useCallback(
    (id: string) => {
      setDeviceId(id);
      deviceIdRef.current = id;
      if (activeRef.current) {
        stopTracks();
        void begin(id);
      }
    },
    [begin, stopTracks],
  );

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  // Saat elemen <video> berganti (mis. masuk/keluar layar penuh), pasang ulang
  // stream yang sudah berjalan. Tanpa ini elemen baru tampil hitam.
  useEffect(() => {
    const video = videoRef.current;
    if (video && streamRef.current && video.srcObject !== streamRef.current) {
      video.srcObject = streamRef.current;
      void video.play().catch(() => {
        /* autoplay bisa ditahan browser */
      });
    }
  });

  return {
    videoRef,
    active,
    starting,
    hasStream,
    fallback,
    error,
    devices,
    deviceId,
    start,
    stop,
    selectDevice,
  };
}
