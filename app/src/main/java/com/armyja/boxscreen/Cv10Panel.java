package com.armyja.boxscreen;

import android.app.PendingIntent;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.hardware.usb.UsbConstants;
import android.hardware.usb.UsbDevice;
import android.hardware.usb.UsbDeviceConnection;
import android.hardware.usb.UsbEndpoint;
import android.hardware.usb.UsbInterface;
import android.hardware.usb.UsbManager;
import android.os.Build;
import android.os.SystemClock;
import android.util.Log;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

/**
 * Sends the HUAWEI VR Glass CV10 panel power-on command over its USB PCUI port.
 *
 * <p>On Samsung hosts the glasses can enumerate as {@code HUAWEIAV03} with a valid
 * external display mode while the panels stay dark. The vendor path is the glasses
 * PCUI serial interface (interface 0, vendor specific ff/13/12, bulk OUT 0x01 /
 * bulk IN 0x81), which answers AT commands. This mirrors what the original Huawei
 * service does through {@code AT^SWITCHSCREEN=1}.
 */
final class Cv10Panel {
    private static final String TAG = "BoxScreenCV10";
    private static final int HUAWEI_VID = 0x12d1;
    private static final int CV10_PID = 0x107e;
    private static final String ACTION_USB_PERMISSION = "com.armyja.boxscreen.CV10_USB_PERMISSION";

    private Cv10Panel() { }

    static UsbDevice find(Context context) {
        UsbManager manager = (UsbManager) context.getSystemService(Context.USB_SERVICE);
        if (manager == null) return null;
        for (UsbDevice device : manager.getDeviceList().values()) {
            if (device.getVendorId() == HUAWEI_VID && device.getProductId() == CV10_PID) {
                return device;
            }
        }
        return null;
    }

    /**
     * Requests USB access when needed and sends the panel-on command.
     *
     * @param callback invoked on the main thread with a human readable result
     */
    static void wakeWhenPermitted(Context context, java.util.function.Consumer<String> callback) {
        Context app = context.getApplicationContext();
        UsbManager manager = (UsbManager) app.getSystemService(Context.USB_SERVICE);
        UsbDevice device = find(app);
        if (manager == null) {
            callback.accept("USB 服务不可用");
            return;
        }
        if (device == null) {
            callback.accept("未检测到 CV10（12d1:107e）");
            return;
        }
        if (manager.hasPermission(device)) {
            callback.accept(wake(manager, device));
            return;
        }

        BroadcastReceiver receiver = new BroadcastReceiver() {
            @Override public void onReceive(Context c, Intent intent) {
                boolean granted = ACTION_USB_PERMISSION.equals(intent.getAction())
                        && intent.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false);
                try {
                    app.unregisterReceiver(this);
                } catch (IllegalArgumentException ignored) { }
                if (granted) {
                    callback.accept(wake(manager, device));
                } else {
                    callback.accept("未授权访问 CV10 USB 接口");
                }
            }
        };

        IntentFilter filter = new IntentFilter(ACTION_USB_PERMISSION);
        int flags = 0;
        if (Build.VERSION.SDK_INT >= 33) {
            flags = Context.RECEIVER_NOT_EXPORTED;
        }
        if (Build.VERSION.SDK_INT >= 33) {
            app.registerReceiver(receiver, filter, flags);
        } else {
            app.registerReceiver(receiver, filter);
        }

        // The system fills in EXTRA_PERMISSION_GRANTED, so the PendingIntent must
        // stay mutable; the broadcast still targets this package only.
        int piFlags = PendingIntent.FLAG_UPDATE_CURRENT;
        if (Build.VERSION.SDK_INT >= 31) {
            piFlags |= PendingIntent.FLAG_MUTABLE;
        }
        PendingIntent intent = PendingIntent.getBroadcast(app, 0,
                new Intent(ACTION_USB_PERMISSION).setPackage(app.getPackageName()), piFlags);
        manager.requestPermission(device, intent);
    }

    /** Blocking variant: only call when access was already granted. */
    static String wake(UsbManager manager, UsbDevice device) {
        UsbInterface port = null;
        for (int i = 0; i < device.getInterfaceCount(); i++) {
            UsbInterface candidate = device.getInterface(i);
            if (candidate.getId() == 0
                    && candidate.getInterfaceClass() == UsbConstants.USB_CLASS_VENDOR_SPEC
                    && candidate.getInterfaceSubclass() == 0x13
                    && candidate.getInterfaceProtocol() == 0x12) {
                port = candidate;
                break;
            }
        }
        if (port == null) return "未找到 CV10 PCUI 接口（ff/13/12）";

        UsbEndpoint out = null;
        UsbEndpoint in = null;
        for (int i = 0; i < port.getEndpointCount(); i++) {
            UsbEndpoint endpoint = port.getEndpoint(i);
            if (endpoint.getType() != UsbConstants.USB_ENDPOINT_XFER_BULK) continue;
            if (endpoint.getAddress() == 0x01) out = endpoint;
            if (endpoint.getAddress() == 0x81) in = endpoint;
        }
        if (out == null || in == null) return "CV10 PCUI 端点不符（0x01/0x81）";

        UsbDeviceConnection connection = manager.openDevice(device);
        if (connection == null) return "无法打开 CV10 USB 设备";
        try {
            if (!connection.claimInterface(port, false)) return "无法占用 CV10 PCUI 接口";
            try {
                String model = command(connection, out, in, "AT^DEVMODEL?");
                String version = command(connection, out, in, "AT^SWVER");
                Log.i(TAG, "DEVMODEL=" + model + " SWVER=" + version);
                if (!(model + ' ' + version).toUpperCase(Locale.ROOT).contains("CV10")) {
                    return "未取得 CV10 身份应答，未发送开屏指令：" + model;
                }
                String wake = command(connection, out, in, "AT^SWITCHSCREEN=1");
                return "CV10 开屏应答：" + wake;
            } finally {
                connection.releaseInterface(port);
            }
        } finally {
            connection.close();
        }
    }

    private static String command(UsbDeviceConnection connection, UsbEndpoint out, UsbEndpoint in,
                                  String command) {
        byte[] request = (command + "\r\n").getBytes(StandardCharsets.US_ASCII);
        try {
            if (connection.bulkTransfer(out, request, request.length, 1500) != request.length) {
                return "发送未完成";
            }
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] packet = new byte[Math.max(64, in.getMaxPacketSize())];
            long deadline = SystemClock.elapsedRealtime() + 2000;
            while (SystemClock.elapsedRealtime() < deadline && bytes.size() < 4096) {
                int read = connection.bulkTransfer(in, packet, packet.length, 250);
                if (read <= 0) continue;
                bytes.write(packet, 0, read);
                String text = bytes.toString("US-ASCII");
                if (text.matches("(?s).*(^|[\r\n])(OK|ERROR)[\r\n]+$")) break;
            }
            String result = bytes.toString("US-ASCII").trim();
            return result.isEmpty() ? "无应答" : result;
        } catch (java.io.IOException e) {
            return "USB 传输失败：" + e.getMessage();
        }
    }
}
