// SPDX-License-Identifier: GPL-2.0
// Copyright 2024 Cix Technology Group Co., Ltd. All Rights Reserved.
#ifndef __CIX_SKY1_SOC_H__
#define __CIX_SKY1_SOC_H__

#include <linux/types.h>
#include <linux/reset.h>
#include <linux/clk.h>
#include <linux/devfreq.h>
#include <linux/devfreq-event.h>
#include "aipu_priv.h"

#define CIX_NPU_PD_MAX_NUM				(3)
struct cix_aipu_priv {
	struct device *pd_core[CIX_NPU_PD_MAX_NUM];
	/* True when this driver called pm_runtime_enable() on pd_core[i]. */
	bool pd_core_pm_enabled[CIX_NPU_PD_MAX_NUM];
	struct device_link *link;
	struct device *opp_pmdomain;
	struct device_link *opp_dl;
	struct devfreq_dev_profile devfreq_profile;
	struct devfreq *devfreq;
};

int sky1_npu_pm_runtime_get_sync(struct device *dev);
int sky1_npu_pm_runtime_put(struct device *dev);

#endif /* __CIX_SKY1_SOC_H__ */
