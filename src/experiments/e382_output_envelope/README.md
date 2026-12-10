# e382 输出封装审核

静态修复完成，非新历史重生成。主结果使用 matched_runner/report_sparc.json：恢复完整SQL封装后施加原value_snap；原report_sparc.json另保留不经过该步骤的诊断，不混淆。

发现全局value_snap将drivers.forename=Lewis改成driverRef中的lewis，故首次静态表的首轮新增1是后处理差异，不是生成突破。

语法安全测试通过，非法主体仍拒绝，未改全局parser/默认部署。详见RESULTS_MATCHED_STATIC.md及e381/REVIEW_COMPLETE.md。
