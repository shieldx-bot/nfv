/*
 * Title:        CloudSimSDN + SFC
 * Description:  SFC extension for CloudSimSDN
 * Licence:      GPL - http://www.gnu.org/copyleft/gpl.html
 *
 * Copyright (c) 2018, The University of Melbourne, Australia
 */

package org.cloudbus.cloudsim.sdn.sfc;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.cloudbus.cloudsim.Cloudlet;
import org.cloudbus.cloudsim.Log;
import org.cloudbus.cloudsim.UtilizationModel;
import org.cloudbus.cloudsim.UtilizationModelFull;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.sdn.Packet;
import org.cloudbus.cloudsim.sdn.SDNBroker;
import org.cloudbus.cloudsim.sdn.nos.NetworkOperatingSystem;
import org.cloudbus.cloudsim.sdn.nos.ChannelManager;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNDatacenter;
import org.cloudbus.cloudsim.sdn.virtualcomponents.SDNVm;
import org.cloudbus.cloudsim.sdn.workload.Processing;
import org.cloudbus.cloudsim.sdn.workload.Request;
import org.cloudbus.cloudsim.sdn.workload.Transmission;

/**
 * Network packet forwarding module to enforce SFC for a SFC policy.
 * This module checks every packet passing within a data center in a NOS.
 * If the tuple of (source, destination, flowId) is matching to the SFC policy,
 * the packet is forwarded to the series of SFs in SFC.
 * Default forwarding rule: Round Robin based on the number of packets.
 * For example, 5th packet to the SF with 3 duplicated SFs will be forwarded to
 * the 2nd one.
 *
 * @author Jungmin Jay Son
 * @since CloudSimSDN 3.0
 */
public class ServiceFunctionForwarder {

	/** NOS which will call this forwarder. One forwarder per NOS */
	protected NetworkOperatingSystem nos;

	/**
	 * SFC policies used by the forwarder. Every packet will be investigated if any
	 * policy in this table matches.
	 * Key (String): tuple of (src,dst,flowid) in String data
	 * Value (SFCPolicy): SFCPolicy object corresponds to the key.
	 */
	protected HashMap<String, ServiceFunctionChainPolicy> policyTable = new HashMap<String, ServiceFunctionChainPolicy>(); // getKey(srcVM,
																															// dstVM,
																															// flowID)
																															// ->
																															// ServiceFunctionChainPolicy

	/**
	 * A pool of duplicated VMs/SFs used for auto-scaling.
	 * Key: original VM id
	 * Value: the list of duplicated VMs for the original VM (including the original
	 * VM).
	 * Supports both ServiceFunction (middlebox) and regular VM duplication.
	 */
	protected Map<Integer, List<SDNVm>> sfPool; // Service Function Pool for Auto-Scaling

	/**
	 * Counter for each SF (only original SF, not for duplicated SF). It counts how
	 * many packets are forwarded for the SF.
	 */
	protected Map<Integer, Long> orgSfCounter;

	/**
	 * A map to retrieve the original VM by using a duplicated VM. This is to find
	 * the original VM in multi-cloud environment.
	 */
	protected static Map<Integer, SDNVm> sfOriginalMap = new HashMap<Integer, SDNVm>(); // new extra VM --> original VM.

	public ServiceFunctionForwarder(NetworkOperatingSystem netOS) {
		this.nos = netOS;
		sfPool = new HashMap<Integer, List<SDNVm>>();
		orgSfCounter = new HashMap<Integer, Long>();
	}

	public Packet enforceSFC(Packet orgPkt) {
		Packet pkt = orgPkt;
		int src = pkt.getOrigin();
		int dst = pkt.getDestination();
		int flowId = pkt.getFlowId();

		// Encapsulate a packet, if it needs to go through SFC.
		if (policyTable.containsKey(ChannelManager.getChannelKey(src, dst, flowId))) {
			// SFC Policy should be enforced!
			ServiceFunctionChainPolicy policy = policyTable.get(ChannelManager.getChannelKey(src, dst, flowId));
			pkt = encapsulatePacket(orgPkt, policy);
		}
		return pkt;
	}

	public void processVmCreateDyanmicAck(ServiceFunction newSf) {
		ServiceFunction orgSf = (ServiceFunction) sfOriginalMap.get(newSf.getId());
		addDuplicatedPath(orgSf, newSf);
	}

	public void processVmCreateDyanmicFailed(ServiceFunction newSf) {
		// VM creation failed in this Datacenter.
		// Find another datacenter to create this VM.
		nos.removeExtraVm(newSf);
		createDuplicatedSFMultiDataCenter(newSf);

	}

	public void processVmCreateDyanmicFailedGeneral(SDNVm newVm) {
		try {
			nos.removeExtraVm(newVm);
		} catch (Exception ignored) {
		}
		SDNVm orgVm = sfOriginalMap.remove(newVm.getId());
		if (orgVm != null) {
			List<SDNVm> list = sfPool.get(orgVm.getId());
			if (list != null) {
				list.remove(newVm);
				if (list.size() <= 1)
					sfPool.remove(orgVm.getId());
				else
					sfPool.put(orgVm.getId(), list);
			}
		}
	}

	private void createDuplicatedSFMultiDataCenter(ServiceFunction newSf) {
		ServiceFunction orgSf = (ServiceFunction) sfOriginalMap.get(newSf.getId());
		List<String> optDc = orgSf.getOptionalDatacenters();
		if (optDc != null && optDc.size() > 0) {
			SDNDatacenter nextDc = SDNBroker.getDataCenterByName(optDc.get(0));
			Log.printLine(CloudSim.clock() + ": Create SF(" + orgSf + ") in another Datacenter: " + nextDc);
			nextDc.getNOS().addExtraVm(newSf, nos);
			newSf.setNetworkOperatingSystem(nextDc.getNOS());
		}

	}

	private Packet encapsulatePacket(Packet orgPacket, ServiceFunctionChainPolicy policy) {
		List<Integer> sfc = policy.getServiceFunctionChain();
		// Log.printLine(CloudSim.clock() + ": ServiceFunctionForwarder.enforceSFC(): "+
		// orgPacket + " going through the chain of " + sfc);

		policy.addMonitoredDelayDataPacket(orgPacket);
		Packet pkt = orgPacket;

		for (int i = sfc.size() - 1; i >= 0; i--) {
			int sfId = sfc.get(i);
			pkt = redirectRequest(policy, pkt, sfId);
		}
		return pkt;
	}

	private Packet redirectRequest(ServiceFunctionChainPolicy policy, Packet orgPacket, int sfId) {
		int srcVmId = orgPacket.getOrigin();
		int dstVmId = orgPacket.getDestination();
		int flowId = orgPacket.getFlowId();
		long packetSize = orgPacket.getSize();
		Request orgPayload = orgPacket.getPayload();

		int userId = orgPayload.getUserId();

		Request encapsulatedReq = new Request(userId);

		ServiceFunction orgSF = (ServiceFunction) NetworkOperatingSystem.findVmGlobal(sfId);

		// Load balancing
		ServiceFunction sf = loadbalanceSF(orgSF, policy);

		// Debug only
		NetworkOperatingSystem sfNOS = sf.getNetworkOperatingSystem();
		if (sfNOS == null)
			sfNOS = this.nos;
		// Log.printLine("ServiceFunctionForwarder.redirectRequest: "+ sfNOS.getName() +
		// " for policy: "+policy);

		// Create the latter request (SF -> DestVM)
		long sfProcessingSize = sf.getMIperOperation();

		Processing sfProc = createRequestActivityProcessing((int) encapsulatedReq.getRequestId(), sf.getId(), userId,
				sfProcessingSize);
		Transmission sfToDst = createRequestActivityTransmission(sf.getId(), dstVmId, flowId,
				packetSize, orgPayload, orgPacket);

		encapsulatedReq.addActivity(sfProc);
		encapsulatedReq.addActivity(sfToDst);

		// Create the former request (SourceVM -> SF), which includes the latter request
		// processing afterwards.
		Transmission srcToSf = createRequestActivityTransmission(srcVmId, sf.getId(), flowId,
				packetSize, encapsulatedReq, null);

		// Log.printLine(CloudSim.clock() + ":
		// ServiceFunctionForwarder.redirectRequest(): "+ orgPacket + ": redirected to:
		// " + orgSF + " (LB to "+sf+")");

		return srcToSf.getPacket();
	}

	protected ServiceFunction loadbalanceSF(ServiceFunction orgSF, ServiceFunctionChainPolicy policy) {
		// Get a SF for load balacing with Round robin method.
		List<SDNVm> sfList = sfPool.get(orgSF.getId());
		if (sfList == null || sfList.isEmpty())
			return orgSF;
		List<SDNVm> alive = new ArrayList<SDNVm>();
		for (SDNVm v : sfList) {
			SDNVm g = (SDNVm) NetworkOperatingSystem.findVmGlobal(v.getId());
			if (g != null && g.getHost() != null)
				alive.add(v);
		}
		if (alive.isEmpty())
			return orgSF;

		Long count = orgSfCounter.get(orgSF.getId());
		if (count == null)
			count = 0L;

		int index = (int) (count % alive.size()); // Round robin.
		ServiceFunction selectedSF = (ServiceFunction) alive.get(index);
		orgSfCounter.put(orgSF.getId(), count + 1);

		return selectedSF;
	}

	private Processing createRequestActivityProcessing(int cloudletId, int vmId, int userId, long workloadSize) {
		int peNum = 1;
		long fileSize = 300;
		long outputSize = 300;
		UtilizationModel utilizationModel = new UtilizationModelFull();

		Cloudlet cloudlet = new Cloudlet(cloudletId, workloadSize, peNum,
				fileSize, outputSize, utilizationModel, utilizationModel, utilizationModel);

		cloudlet.setUserId(userId);
		cloudlet.setVmId(vmId);

		Processing proc = new Processing(cloudlet);

		return proc;
	}

	private Transmission createRequestActivityTransmission(int fromVmId, int toVmId, int flowId,
			long packetSize, Request payload, Packet orgPacket) {
		Transmission trans = new Transmission(fromVmId, toVmId, packetSize, flowId, payload, orgPacket);

		return trans;
	}

	public void addPolicy(ServiceFunctionChainPolicy policy) {
		policyTable.put(ChannelManager.getChannelKey(policy.getSrcId(), policy.getDstId(), policy.getFlowId()), policy);
	}

	public void addDuplicatedSF(ServiceFunction orgSf, ServiceFunction newSf) {
		sfOriginalMap.put(orgSf.getId(), orgSf);
		sfOriginalMap.put(newSf.getId(), orgSf);

		List<SDNVm> sfList = sfPool.get(orgSf.getId());
		if (sfList == null) {
			sfList = new ArrayList<SDNVm>();
			sfList.add(orgSf); // add original SF to the first element
		}
		sfList.add(newSf);
		sfPool.put(orgSf.getId(), sfList);

		if (orgSfCounter.get(orgSf.getId()) == null) {
			orgSfCounter.put(orgSf.getId(), 0L);
		}

		nos.addExtraVm(newSf, nos); // This function will create a VM and get a callback, which will call
									// this.processVmCreateDyanmicAck() at last.
	}

	/**
	 * Duplicate a regular VM (endpoint, not a ServiceFunction) for horizontal
	 * scaling.
	 * It registers the duplicate in the same pool used by the SFC forwarder so that
	 * cloudlets / traffic can be load-balanced across (original, duplicates).
	 */
	public void addDuplicatedVm(SDNVm orgVm, SDNVm newVm) {
		sfOriginalMap.put(orgVm.getId(), orgVm);
		sfOriginalMap.put(newVm.getId(), orgVm);

		List<SDNVm> vmList = sfPool.get(orgVm.getId());
		if (vmList == null) {
			vmList = new ArrayList<SDNVm>();
			vmList.add(orgVm); // add original VM to the first element
		}
		vmList.add(newVm);
		sfPool.put(orgVm.getId(), vmList);

		nos.addExtraVm(newVm, nos); // async VM creation (SDN_VM_CREATE_DYNAMIC)
	}

	/**
	 * Return the whole replica group of a VM (original + duplicates), or null
	 * if the VM has never been scaled out.
	 */
	public List<SDNVm> getAllDuplicatedVm(int vmId) {
		List<SDNVm> list = sfPool.get(vmId);
		if (list == null || list.isEmpty())
			return null;
		List<SDNVm> alive = new ArrayList<SDNVm>();
		for (SDNVm v : list) {
			SDNVm g = (SDNVm) NetworkOperatingSystem.findVmGlobal(v.getId());
			if (g != null && g.getHost() != null)
				alive.add(v);
		}
		return alive.isEmpty() ? null : alive;
	}

	public List<SDNVm> getAllDuplicatedVmRaw(int vmId) {
		return sfPool.get(vmId);
	}

	public boolean removeDuplicatedSF(ServiceFunction sf) {
		SDNVm orgVm = sfOriginalMap.get(sf.getId());
		if (orgVm == null)
			orgVm = sf;
		List<SDNVm> sfList = sfPool.get(orgVm.getId());
		if (sfList == null || sfList.size() <= 1) {
			// Cannot remove more SF
			return false;
		}
		SDNVm removedSF = sfList.remove(sfList.size() - 1); // Always remove the last one.
		sfPool.put(orgVm.getId(), sfList);

		nos.removeExtraVm(removedSF);

		return true;
	}

	public List<ServiceFunction> getAllDuplicatedSF(ServiceFunction orgSf) {
		List<SDNVm> allSf = sfPool.get(orgSf.getId());
		List<ServiceFunction> out = new ArrayList<ServiceFunction>();
		if (allSf == null) {
			out.add(orgSf);
			sfPool.put(orgSf.getId(), new ArrayList<SDNVm>(out));
			return out;
		}
		for (SDNVm v : allSf)
			out.add((ServiceFunction) v);
		return out;
	}

	protected void addDuplicatedPath(ServiceFunction orgSf, ServiceFunction newSf) {
		int orgSfId = orgSf.getId();
		int newSfId = newSf.getId();
		nos.addExtraPath(orgSfId, newSfId);
	}

	public SDNVm getOriginalSF(int vmId) {
		return ServiceFunctionForwarder.sfOriginalMap.get(vmId);
	}

	private List<SDNVm> findDuplicatedVmList(int vmId) {
		// returns the number of duplicated VMs
		SDNVm orgSf = getOriginalSF(vmId);
		if (orgSf != null)
			return sfPool.get(orgSf.getId());
		return null;
	}

	// private long getDuplicatedPathBandwidth(ServiceFunctionChainPolicy policy,
	// int fromId, int toId) {
	// // Duplicated SF is managed by the forwarder. Policy class only contains the
	// master information of the policy.
	// // Specific information of implemented policy is maintained by Forwarder
	// class.
	// int fromNum = 1;
	// int toNum = 1;

	// List<SDNVm> fromList = findDuplicatedVmList(fromId);
	// if(fromList != null)
	// fromNum = fromList.size();

	// List<SDNVm> toList = findDuplicatedVmList(toId);
	// if(toList != null)
	// toNum = toList.size();

	// int numCombination = fromNum * toNum;
	// long totalBw = policy.getTotalBandwidth();
	// if(totalBw <= 0) totalBw = policy.getInitialBandwidth();
	// return (totalBw <= 0) ? 0 : Math.max(1, totalBw / numCombination);
	// }
		private long getDuplicatedPathBandwidth(ServiceFunctionChainPolicy policy, int fromId, int toId) {
		int fromNum = 1;
		int toNum = 1;
		
		List<SDNVm> fromList = findDuplicatedVmList(fromId);
		if (fromList != null && !fromList.isEmpty()) {
			fromNum = fromList.size();
		}

		List<SDNVm> toList = findDuplicatedVmList(toId);
		if (toList != null && !toList.isEmpty()) {
			toNum = toList.size();
		}

		// 1. Lấy tổng băng thông cam kết của SFC Flow
		long totalBw = policy.getTotalBandwidth();
		if (totalBw <= 0) {
			totalBw = policy.getInitialBandwidth();
		}
		if (totalBw <= 0) {
			return 0;
		}

		// 2. Chia đều hạn mức Flow cho tất cả các nhánh ảo song song
		int numCombination = Math.max(1, fromNum * toNum);
		long allocatedFlowBwPerChannel = Math.max(1, totalBw / numCombination);

		// 3. Giới hạn bởi năng lực vNIC vật lý của VM nguồn và VM đích
		SDNVm fromVm = (SDNVm) NetworkOperatingSystem.findVmGlobal(fromId);
		SDNVm toVm = (SDNVm) NetworkOperatingSystem.findVmGlobal(toId);
		long maxSrcBw = (fromVm != null && fromVm.getBw() > 0) ? fromVm.getBw() : totalBw;
		long maxDstBw = (toVm != null && toVm.getBw() > 0) ? toVm.getBw() : totalBw;

		// Băng thông kênh ảo là min giữa hạn mức chia tải và giới hạn vNIC
		return Math.min(allocatedFlowBwPerChannel, Math.min(maxSrcBw, maxDstBw));
	}
	
	

	private List<Integer> generateDuplicatedVmIdList(int vmId) {
		// Generate a list of duplicated Source / Destination VMs
		List<Integer> list = new ArrayList<Integer>();
		{
			List<SDNVm> sfList = findDuplicatedVmList(vmId);
			if (sfList == null) {
				list.add(vmId);
			} else {
				for (SDNVm dupSf : sfList)
					list.add(dupSf.getId());
			}
		}
		return list;
	}

	private void updateDuplicatedSectionBandwidth(ServiceFunctionChainPolicy policy, int fromId, int toId) {
		long sectionBw = getDuplicatedPathBandwidth(policy, fromId, toId);
		if (sectionBw <= 0)
			return; // không có thông tin bw -> không ghi đè channel
		policy.setSectionBandwidth(fromId, sectionBw);
		Log.printLine(CloudSim.clock() + ": ServiceFunctionForwarder.updateDuplicatedSectionBandwidth(): " + policy
				+ ", totalBw=" + policy.getTotalBandwidth() + ", sectionBW=" + sectionBw + "(fromId =" + fromId + ")");

		List<Integer> fromList = generateDuplicatedVmIdList(fromId);
		List<Integer> toList = generateDuplicatedVmIdList(toId);

		for (int dupFromId : fromList) {
			for (int dupToId : toList) {
				// Update currently working Channels
				nos.updateChannelBandwidth(dupFromId, dupToId, policy.getFlowId(), sectionBw);
				// Update ARC for future channel creation
				nos.updateBandwidthFlow(dupFromId, dupToId, policy.getFlowId(), sectionBw);
			}
		}
	}

	public void redistributeDuplicatedPathBandwidth(ServiceFunctionChainPolicy policy) {
		List<Integer> vmIds = policy.getServiceFunctionChainIncludeVM();
		for (int i = 0; i < vmIds.size() - 1; i++) {
			int fromId = vmIds.get(i);
			int toId = vmIds.get(i + 1);

			updateDuplicatedSectionBandwidth(policy, fromId, toId);
		}
	}

	public void redistributeDuplicatedPathBandwidthAllChain(ServiceFunction orgSf) {
		// Find all policies including this SF
		// Update all policies bandwidth, as the number of duplicated SFs in the policy
		// is changed.
		for (ServiceFunctionChainPolicy policy : getAllPolicies()) {
			if (policy.isSFIncludedInChain(orgSf.getId())) {
				redistributeDuplicatedPathBandwidth(policy);
			}
		}
	}

	/**
	 * Re-distribute the path bandwidth of all SFC policies in which the given VM
	 * (regular endpoint or SF) appears — including the src/dst endpoints of the
	 * chain.
	 * Called after duplicating a regular VM (vm01/02/03).
	 */
	public void redistributeDuplicatedPathBandwidthAllVm(int vmId) {
		for (ServiceFunctionChainPolicy policy : getAllPolicies()) {
			if (policy.getServiceFunctionChainIncludeVM().contains(vmId)) {
				redistributeDuplicatedPathBandwidth(policy);
			}
		}
	}

	public Collection<ServiceFunctionChainPolicy> getAllPolicies() {
		return policyTable.values();
	}

	public void resetSFCMonitor() {
		for (ServiceFunctionChainPolicy policy : getAllPolicies()) {
			policy.resetMonitoredDelayData();
			policy.resetMonitoredBwData();
		}
	}

	public void updateSFCMonitor(int fromId, int toId, int flowId, long processedBytes) {
		/*
		 * ServiceFunction orgSf;
		 * if((orgSf = sfOriginalMap.get(fromId)) != null)
		 * fromId = orgSf.getId();
		 * 
		 * if((orgSf = sfOriginalMap.get(toId)) != null)
		 * toId = orgSf.getId();
		 */

		for (ServiceFunctionChainPolicy policy : getAllPolicies()) {
			// Find a policy with the same flow ID.
			if (policy.getFlowId() == flowId) {
				boolean success = policy.addMonitoredBwData(fromId, toId, processedBytes);
				if (success) {
					// Log.printLine(CloudSim.clock() + ": ServiceFunctionForwarder.updateMonitor():
					// "+ policy + ", network_bytes=" + processedBytes);
				}
			}
		}
	}
}
