package org.cloudbus.cloudsim.algorithms;

import org.cloudbus.cloudsim.Log;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.sdn.nos.NetworkOperatingSystem;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunction;

import java.util.ArrayList;
import java.util.List;

/**
 * Active-Standby method (1:1 redundancy) theo ETSI NFV-REL 003, mục 6.2.3.2.
 * <p>
 * Mô hình: 1 instance Active xử lý traffic, 1 instance Standby giữ trạng thái
 * đồng bộ nhưng không xử lý traffic chủ đạo. Khi Active lỗi, Standby nâng lên
 * thành Active sau thời gian failover (detectionTime + failoverDelay).
 * <p>
 * Chỉ số thu thập theo ETSI: failover count, downtime, detection time,
 * switchover time, availability, MTTR.
 *
 * <p>Cách dùng: broker gọi {@link #step(double, boolean)} một lần mỗi step
 * mô phỏng, với {@code activeFailed} lấy từ module giám sát lỗi hiện có.
 */
public class ActiveStandbyMethod {

    /** Trạng thái của một VNF instance. */
    public enum VnfState {
        ACTIVE,               // đang xử lý traffic
        STANDBY,              // chờ, đồng bộ trạng thái
        FAILED,               // lỗi, không thể phục vụ
        FAILOVER_IN_PROGRESS, // đang trong quá trình chuyển đổi
        RECOVERING            // đang khôi phục (dùng cho switchback)
    }

    /** Callback để module đánh giá/module nghiệp vụ phản ứng với sự kiện failover. */
    public interface FailoverListener {
        /** Gọi khi hoàn tất failover: failedActive -> newActive. */
        void onFailover(ServiceFunction failedActive, ServiceFunction newActive,
                        double detectionTimeSec, double switchoverTimeSec);
        /** Gọi khi trạng thái của một VNF thay đổi. */
        void onStateChange(ServiceFunction vnf, VnfState oldState, VnfState newState);
        /** Gọi khi đồng bộ trạng thái Active -> Standby hoàn tất. */
        void onSyncCompleted(ServiceFunction active, ServiceFunction standby);
    }

    // ---------- VNF instances ----------
    private ServiceFunction activeSf;
    private ServiceFunction standbySf;
    private final NetworkOperatingSystem nos;
    private final FailoverListener listener;
    private final List<FailoverListener> listeners = new ArrayList<>();

    // ---------- Tham số thời gian (đơn vị: giây, cùng đơn vị với CloudSim.clock()) ----------
    private final double syncIntervalSec;     // chu kỳ đồng bộ active -> standby
    private final double failoverDelaySec;    // độ trễ chuyển traffic sau khi phát hiện lỗi
    private final double detectionTimeSec;    // thời gian phát hiện lỗi (miss heartbeat)

    // ---------- Trạng thái ----------
    private volatile VnfState activeState = VnfState.ACTIVE;
    private volatile VnfState standbyState = VnfState.STANDBY;
    private volatile boolean failoverInProgress = false;
    private volatile boolean activeIsUp = true;
    private volatile boolean standbyIsUp = true;

    // ---------- Thời gian đánh dấu ----------
    private double lastSyncTime = 0;
    private double failureDetectedTime = -1;
    private double failoverStartTime = -1;
    private double serviceStartTime;

    // ---------- Chỉ số độ tin cậy theo ETSI NFV-REL 003 ----------
    private int failoverCount = 0;
    private double totalDowntimeSec = 0;         // tổng thời gian dịch vụ ngừng
    private double totalDetectionTimeSec = 0;    // tổng thời gian phát hiện lỗi
    private double totalSwitchoverTimeSec = 0;   // tổng thời gian chuyển đổi (detection + failoverDelay)
    private double lastFailureStartTime = -1;    // để tính downtime của sự cố hiện tại

    /**
     * @param activeSf         VNF instance đang Active (chính)
     * @param standbySf        VNF instance Standby (phụ)
     * @param nos              Network Operating System để cập nhật routing khi failover
     * @param syncIntervalSec  chu kỳ đồng bộ trạng thái (giây)
     * @param failoverDelaySec độ trễ chuyển traffic sang Standby (giây)
     * @param detectionTimeSec thời gian phát hiện lỗi Active (giây)
     * @param listener         listener nhận sự kiện failover (có thể null)
     */
    public ActiveStandbyMethod(ServiceFunction activeSf, ServiceFunction standbySf,
                               NetworkOperatingSystem nos,
                               double syncIntervalSec, double failoverDelaySec,
                               double detectionTimeSec, FailoverListener listener) {
        if (activeSf == null || standbySf == null || nos == null) {
            throw new IllegalArgumentException("activeSf, standbySf và nos không được null");
        }
        this.activeSf = activeSf;
        this.standbySf = standbySf;
        this.nos = nos;
        this.syncIntervalSec = syncIntervalSec;
        this.failoverDelaySec = failoverDelaySec;
        this.detectionTimeSec = detectionTimeSec;
        this.listener = listener;
        this.serviceStartTime = CloudSim.clock();

        // Đánh dấu trạng thái ban đầu (không gọi listener vì đối tượng chưa khởi tạo xong)
        activeState = VnfState.ACTIVE;
        standbyState = VnfState.STANDBY;
        Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Khởi tạo: Active=" + activeSf.getId()
                + ", Standby=" + standbySf.getId());
    }

    /**
     * Gọi 1 lần mỗi step mô phỏng.
     *
     * @param currentTime  thời gian hiện tại của simulation (CloudSim.clock())
     * @param activeFailed true nếu module giám sát lỗi báo Active VNF đang lỗi
     */
    public synchronized void step(double currentTime, boolean activeFailed) {
        // Trường hợp A: Active đã lỗi và chưa bắt đầu failover -> chờ đủ detectionTime
        if (!activeIsUp && !failoverInProgress) {
            if (failureDetectedTime >= 0 && currentTime - failureDetectedTime >= detectionTimeSec) {
                startFailover(currentTime);
            }
            return;
        }

        // Trường hợp B: Active bình thường -> định kỳ đồng bộ trạng thái
        if (activeIsUp && !activeFailed && !failoverInProgress) {
            if (currentTime - lastSyncTime >= syncIntervalSec) {
                syncState(currentTime);
                lastSyncTime = currentTime;
            }
            return;
        }

        // Trường hợp C: Lỗi Active vừa được phát hiện -> đánh dấu, chờ detectionTime
        if (activeIsUp && activeFailed && !failoverInProgress) {
            activeIsUp = false;
            failureDetectedTime = currentTime;
            lastFailureStartTime = currentTime;
            notifyStateChange(activeSf, activeState, VnfState.FAILED);
            activeState = VnfState.FAILED;
            Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Phát hiện lỗi Active VNF #" + activeSf.getId());
            return;
        }

        // Trường hợp D: Đang trong quá trình failover -> chờ đủ failoverDelay rồi hoàn tất
        if (failoverInProgress && failoverStartTime >= 0
                && currentTime - failoverStartTime >= failoverDelaySec) {
            completeFailover(currentTime);
        }
    }

    /**
     * Báo lỗi Standby (tùy chọn, nếu module giám sát phát hiện Standby cũng down).
     * Khi Stanby lỗi, không thể failover; hệ thống chỉ có Active đơn.
     */
    public synchronized void reportStandbyFailed(double currentTime) {
        if (!standbyIsUp) {
            return; // đã lỗi trước đó
        }
        standbyIsUp = false;
        notifyStateChange(standbySf, standbyState, VnfState.FAILED);
        standbyState = VnfState.FAILED;
        Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Standby VNF #" + standbySf.getId() + " báo lỗi");
    }

    /**
     * Bắt đầu quá trình failover: đánh dấu và chờ failoverDelay.
     */
    private void startFailover(double currentTime) {
        failoverInProgress = true;
        failoverStartTime = currentTime;
        notifyStateChange(standbySf, standbyState, VnfState.FAILOVER_IN_PROGRESS);
        standbyState = VnfState.FAILOVER_IN_PROGRESS;
        Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Bắt đầu failover sang Standby VNF #" + standbySf.getId());
    }

    /**
     * Đồng bộ trạng thái (state replication) từ Active sang Standby.
     */
    private void syncState(double currentTime) {
        try {
            // TODO: Thay bằng API thực tế của bạn, ví dụ:
            // standbySf.updateState(activeSf.getState());
            // standbySf.syncSessionTable(activeSf.getSessionTable());
            if (listener != null) {
                listener.onSyncCompleted(activeSf, standbySf);
            }
            for (FailoverListener l : listeners) {
                l.onSyncCompleted(activeSf, standbySf);
            }
            Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Đã đồng bộ trạng thái Active->Standby");
        } catch (Exception e) {
            Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Lỗi đồng bộ trạng thái: " + e.getMessage());
        }
    }

    /**
     * Hoàn tất failover: hoán đổi vai trò, cập nhật routing, ghi lại chỉ số ETSI.
     */
    private synchronized void completeFailover(double currentTime) {
        double detectionTime = (failureDetectedTime >= 0) ? (failureDetectedTime - lastFailureStartTime) : 0;
        double switchoverTime = detectionTime + failoverDelaySec;

        // Cập nhật routing trong NOS để traffic trỏ sang Standby (mới là Active)
        updateRouting(activeSf, standbySf);

        // Lưu active cũ trước khi hoán đổi
        ServiceFunction oldActive = activeSf;
        VnfState oldActiveState = activeState;

        // Hoán đổi tham chiếu
        activeSf = standbySf;
        standbySf = oldActive;

        // Cập nhật trạng thái
        VnfState prevActiveState = activeState;
        activeState = VnfState.ACTIVE;
        notifyStateChange(activeSf, prevActiveState, VnfState.ACTIVE);

        VnfState prevStandbyState = standbyState;
        standbyState = VnfState.STANDBY;
        notifyStateChange(standbySf, prevStandbyState, VnfState.STANDBY);

        // Ghi chỉ số ETSI
        failoverCount++;
        totalDetectionTimeSec += detectionTime;
        totalSwitchoverTimeSec += switchoverTime;
        if (lastFailureStartTime >= 0) {
            totalDowntimeSec += (currentTime - lastFailureStartTime);
            lastFailureStartTime = -1;
        }

        activeIsUp = true;
        failoverInProgress = false;
        failureDetectedTime = -1;
        failoverStartTime = -1;
        lastSyncTime = currentTime; // reset chu kỳ sync cho instance Active mới

        Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Hoàn tất failover. "
                + "Active mới=VNF #" + activeSf.getId() + ", Standby=VNF #" + standbySf.getId()
                + ", detectionTime=" + detectionTime + "s, switchoverTime=" + switchoverTime + "s");

        if (listener != null) {
            listener.onFailover(oldActive, activeSf, detectionTime, switchoverTime);
        }
        for (FailoverListener l : listeners) {
            l.onFailover(oldActive, activeSf, detectionTime, switchoverTime);
        }
    }

    /**
     * Cập nhật routing trong NOS/SDC khi failover.
     * <p>
     * Mặc định dùng {@link NetworkOperatingSystem#addExtraPath(int, int)} để tạo
     * đường dẫn dự phòng từ VNF cũ sang VNF mới.
     *
     * @param fromVnf VNF bị lỗi (Active cũ)
     * @param toVnf   VNF thay thế (Active mới)
     */
    protected void updateRouting(ServiceFunction fromVnf, ServiceFunction toVnf) {
        try {
            nos.addExtraPath(fromVnf.getId(), toVnf.getId());
            Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Cập nhật routing: VNF #" + fromVnf.getId()
                    + " -> VNF #" + toVnf.getId());
        } catch (Exception e) {
            Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Lỗi cập nhật routing: " + e.getMessage());
        }
    }

    /**
     * Đánh báo Active đã sửa lỗi và sẵn sàng phục vụ lại.
     * Nếu muốn thực hiện switchback (quay lại instance cũ), gọi {@link #switchback(double)}.
     */
    public synchronized void markActiveRecovered(double currentTime) {
        if (activeIsUp && !failoverInProgress) {
            // Active hiện tại đã up, không cần làm gì
            return;
        }
        // Nếu Active đang down nhưng failover chưa xong, chờ completeFailover xử lý
        Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Đã nhận báo Active VNF #" + activeSf.getId()
                + " đã phục hồi");
    }

    /**
     * Thực hiện switchback: quay lại chạy trên VNF Active cũ (instance ban đầu)
     * sau khi nó đã được khôi phục. Tuỳ chọn theo ETSI NFV-REL 003.
     *
     * @param currentTime thời gian mô phỏng hiện tại
     * @return true nếu đã thực hiện switchback, false nếu điều kiện không đủ
     */
    public synchronized boolean switchback(double currentTime) {
        if (failoverInProgress || !activeIsUp || !standbyIsUp) {
            return false;
        }
        // Chỉ switchback nếu instance cũ (hiện là standby) không phải là Active
        // và nó đã ở trạng thái STANDBY (đã được đồng bộ)
        if (standbyState != VnfState.STANDBY) {
            return false;
        }

        // Lưu Active hiện tại (sau failover)
        ServiceFunction currentActive = activeSf;
        ServiceFunction originalActive = standbySf;

        // Cập nhật routing ngược
        updateRouting(currentActive, originalActive);

        // Hoán đổi ngược
        activeSf = originalActive;
        standbySf = currentActive;

        notifyStateChange(activeSf, VnfState.STANDBY, VnfState.ACTIVE);
        activeState = VnfState.ACTIVE;

        notifyStateChange(standbySf, VnfState.ACTIVE, VnfState.STANDBY);
        standbyState = VnfState.STANDBY;

        lastSyncTime = currentTime;

        Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Switchback hoàn tất. "
                + "Active quay lại VNF #" + activeSf.getId());
        return true;
    }

    // ---------- Getter cho chỉ số ETSI NFV-REL 003 ----------

    public synchronized ServiceFunction getActiveVnf() { return activeSf; }

    public synchronized ServiceFunction getStandbyVnf() { return standbySf; }

    public synchronized VnfState getActiveState() { return activeState; }

    public synchronized VnfState getStandbyState() { return standbyState; }

    public synchronized boolean isFailoverInProgress() { return failoverInProgress; }

    public synchronized boolean isActiveUp() { return activeIsUp; }

    public synchronized boolean isStandbyUp() { return standbyIsUp; }

    /** Số lần failover đã xảy ra. */
    public synchronized int getFailoverCount() { return failoverCount; }

    /** Tổng thời gian dịch vụ ngừng (downtime), giây. */
    public synchronized double getTotalDowntimeSec() { return totalDowntimeSec; }

    /** Thời gian phát hiện lỗi trung bình, giây. */
    public synchronized double getAverageDetectionTimeSec() {
        return (failoverCount > 0) ? totalDetectionTimeSec / failoverCount : 0;
    }

    /** Thời gian chuyển đổi trung bình (switchover time), giây. */
    public synchronized double getAverageSwitchoverTimeSec() {
        return (failoverCount > 0) ? totalSwitchoverTimeSec / failoverCount : 0;
    }

    /**
     * MTTR (Mean Time To Recovery) trung bình = detection + failoverDelay,
     * theo ETSI NFV-REL 003 cho phương pháp Active-Standby.
     */
    public synchronized double getMttrSec() {
        return getAverageDetectionTimeSec() + failoverDelaySec;
    }

    /**
     * Tỷ lệ disponibility (availability) = (tổng thời gian - downtime) / tổng thời gian.
     */
    public synchronized double getAvailability() {
        double totalElapsed = CloudSim.clock() - serviceStartTime;
        if (totalElapsed <= 0) {
            return 1.0;
        }
        double avail = (totalElapsed - totalDowntimeSec) / totalElapsed;
        return Math.max(0.0, Math.min(1.0, avail));
    }

    /** Đăng ký listener bổ sung. */
    public void addListener(FailoverListener l) {
        if (l != null) {
            synchronized (listeners) {
                listeners.add(l);
            }
        }
    }

    /** Gỡ listener. */
    public void removeListener(FailoverListener l) {
        synchronized (listeners) {
            listeners.remove(l);
        }
    }

    private void notifyStateChange(ServiceFunction vnf, VnfState oldState, VnfState newState) {
        if (listener != null) {
            listener.onStateChange(vnf, oldState, newState);
        }
        synchronized (listeners) {
            for (FailoverListener l : listeners) {
                l.onStateChange(vnf, oldState, newState);
            }
        }
    }

    /** Đặt lại tất cả chỉ số và trạng thái (dùng lại cho experiment mới). */
    public synchronized void reset(double currentTime) {
        activeState = VnfState.ACTIVE;
        standbyState = VnfState.STANDBY;
        failoverInProgress = false;
        activeIsUp = true;
        standbyIsUp = true;
        lastSyncTime = currentTime;
        failureDetectedTime = -1;
        failoverStartTime = -1;
        serviceStartTime = currentTime;
        failoverCount = 0;
        totalDowntimeSec = 0;
        totalDetectionTimeSec = 0;
        totalSwitchoverTimeSec = 0;
        lastFailureStartTime = -1;
        Log.printLine(CloudSim.clock() + ": ActiveStandbyMethod - Đã reset trạng thái");
    }

    @Override
    public String toString() {
        return String.format(
                "ActiveStandbyMethod{Active=VNF#%d, Standby=VNF#%d, state=%s/%s, failovers=%d, availability=%.4f}",
                (activeSf != null ? activeSf.getId() : -1),
                (standbySf != null ? standbySf.getId() : -1),
                activeState, standbyState, failoverCount, getAvailability());
    }
}