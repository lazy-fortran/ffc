! fo: dispatcher
! Issue #376: select and load the matching runtime archive.
!
! Behavioral oracle. For every backend that has an archive, this builds the
! archives, installs the matching one into a session, emits an executable that
! calls the packaged `_ffc_runtime_probe`, runs it, and requires exit status
! 42. That checks the archive was really loaded and resolved, not merely that
! a file was read.
!
! It also pins the selection contract: a missing archive and a
! backend-mismatched archive each report the
! exact backend, and a blank artifact directory is an error.
!
! The directory is an explicit argument and failure to install a requested
! archive is reported.
module ffc_case_test_session_runtime_archive_compiler
    implicit none
    private
    public :: case_test_session_runtime_archive_compiler
    interface
        subroutine case_test_session_runtime_archive_compiler()
        end subroutine case_test_session_runtime_archive_compiler
    end interface
end module ffc_case_test_session_runtime_archive_compiler

subroutine case_test_session_runtime_archive_compiler()
    use ffc_test_support, only: scratch_path
    use liric_session_bindings, only: liric_session_t, liric_session_create, &
        destroy, lr_session_config_t, lr_operand_desc_t, emit_i32_call, &
        emit_ret_i32_operand, begin_i32_main, finish_and_emit_exe
    use liric_session_runtime_bindings, only: install_runtime_archive, &
        runtime_archive_name, runtime_archive_path, &
        LR_SESSION_BACKEND_ISEL
    use, intrinsic :: iso_c_binding, only: c_int
    implicit none
    save

    character(len=:), allocatable :: build_dir
    character(len=:), allocatable :: artifact_root
    integer :: failures

    build_dir = scratch_path('ffc_runtime_376_build')
    artifact_root = build_dir//'/artifacts'

    failures = 0

    print *, '=== runtime archive selection tests (#376) ==='

    call check_names(failures)
    call build_archives(failures)
    if (failures == 0) then
        call check_probe_runs(LR_SESSION_BACKEND_ISEL, 'isel', failures)
        call check_missing_archive(failures)
        call check_backend_mismatch(failures)
    end if
    call check_blank_directory_is_an_error(failures)

    if (failures /= 0) then
        print *, 'FAIL: ', failures, ' runtime archive check(s) failed'
        stop 1
    end if
    print *, 'PASS: runtime archive selection'

contains

    subroutine run(cmd, exit_stat)
        character(len=*), intent(in) :: cmd
        integer, intent(out) :: exit_stat
        integer :: cmd_stat

        call execute_command_line(cmd, exitstat=exit_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0) exit_stat = -1
    end subroutine run

    subroutine check_names(nfail)
        integer, intent(inout) :: nfail

        if (runtime_archive_name(LR_SESSION_BACKEND_ISEL) /= &
            'ffc-runtime-v2-isel.lrarch') then
            print *, 'FAIL: wrong isel archive name'
            nfail = nfail + 1
        end if
        if (len(runtime_archive_name(2_c_int)) /= 0) then
            print *, 'FAIL: removed copy-patch backend has an archive name'
            nfail = nfail + 1
        end if
        if (len(runtime_archive_name(0_c_int)) /= 0) then
            print *, 'FAIL: obsolete backend has an archive name'
            nfail = nfail + 1
        end if
        if (runtime_archive_path('/root', 'host', LR_SESSION_BACKEND_ISEL) /= &
            '/root/host/ffc-runtime-v2-isel.lrarch') then
            print *, 'FAIL: archive path is not target-qualified'
            nfail = nfail + 1
        end if
    end subroutine check_names

    subroutine build_archives(nfail)
        integer, intent(inout) :: nfail
        integer :: stat

        call run('rm -rf '//build_dir, stat)
        call run('cmake -S runtime -B '//build_dir// &
                 ' -DLIRIC_BUILD_DIR="${LIRIC_BUILD_DIR:-${LIBRARY_PATH}}"'// &
                 ' > '//scratch_path('ffc_runtime_376_cfg.log')//' 2>&1 && cmake --build '// &
                 build_dir//' -j 3 > '//scratch_path('ffc_runtime_376_build.log')//' 2>&1', &
                 stat)
        if (stat /= 0) then
            print *, 'FAIL: could not build runtime archives'
            call run('cat '//scratch_path('ffc_runtime_376_cfg.log')//' '// &
                     scratch_path('ffc_runtime_376_build.log'), stat)
            nfail = nfail + 1
        end if
    end subroutine build_archives

    ! Emits `program main; return _ffc_runtime_probe(); end` through a session
    ! with the archive installed, then requires the executable to exit 42.
    subroutine check_probe_runs(backend, label, nfail)
        integer(c_int), intent(in) :: backend
        character(len=*), intent(in) :: label
        integer, intent(inout) :: nfail
        type(liric_session_t) :: session
        type(lr_session_config_t) :: config
        type(lr_operand_desc_t) :: args(0)
        type(lr_operand_desc_t) :: probe_result
        character(len=:), allocatable :: error_msg
        character(len=:), allocatable :: exe
        integer :: stat

        exe = scratch_path('ffc_runtime_376_probe')

        config = lr_session_config_t()
        config%backend = backend

        call liric_session_create(session, error_msg, config)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: ', label, ' session create: ', trim(error_msg)
            nfail = nfail + 1
            return
        end if

        if (.not. install_runtime_archive(session, artifact_root, backend, &
                                          'host', error_msg)) then
            print *, 'FAIL: ', label, ' archive install: ', trim(error_msg)
            call destroy(session)
            nfail = nfail + 1
            return
        end if

        if (.not. begin_i32_main(session, error_msg)) then
            print *, 'FAIL: ', label, ' begin main: ', trim(error_msg)
            call destroy(session)
            nfail = nfail + 1
            return
        end if
        if (.not. emit_i32_call(session, '_ffc_runtime_probe', args, &
                                probe_result, error_msg)) then
            print *, 'FAIL: ', label, ' probe call: ', trim(error_msg)
            call destroy(session)
            nfail = nfail + 1
            return
        end if
        if (.not. emit_ret_i32_operand(session, probe_result, error_msg)) then
            print *, 'FAIL: ', label, ' return: ', trim(error_msg)
            call destroy(session)
            nfail = nfail + 1
            return
        end if

        call run('rm -f '//exe, stat)
        if (.not. finish_and_emit_exe(session, exe, error_msg)) then
            print *, 'FAIL: ', label, ' emit exe: ', trim(error_msg)
            call destroy(session)
            nfail = nfail + 1
            return
        end if
        call destroy(session)

        call run(exe, stat)
        if (stat /= 42) then
            print *, 'FAIL: ', label, ' probe returned ', stat, ' expected 42'
            nfail = nfail + 1
        end if
        call run('rm -f '//exe, stat)
    end subroutine check_probe_runs

    ! A missing archive must name the backend it was looking for.
    subroutine check_missing_archive(nfail)
        integer, intent(inout) :: nfail
        type(liric_session_t) :: session
        type(lr_session_config_t) :: config
        character(len=:), allocatable :: error_msg

        config = lr_session_config_t()
        config%backend = LR_SESSION_BACKEND_ISEL
        call liric_session_create(session, error_msg, config)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: session create for missing-archive check'
            nfail = nfail + 1
            return
        end if
        if (install_runtime_archive(session, scratch_path('ffc_runtime_376_absent'), &
                                    LR_SESSION_BACKEND_ISEL, 'host', &
                                    error_msg)) then
            print *, 'FAIL: missing archive was accepted'
            nfail = nfail + 1
        else if (index(error_msg, 'ffc-runtime-v2-isel.lrarch') == 0) then
            print *, 'FAIL: missing-archive error does not name the ', &
                'backend artifact: ', trim(error_msg)
            nfail = nfail + 1
        end if
        call destroy(session)
    end subroutine check_missing_archive

    ! A target/backend-mismatched archive must be rejected, naming both the
    ! recorded and the requested backend, rather than silently accepted.
    subroutine check_backend_mismatch(nfail)
        integer, intent(inout) :: nfail
        type(liric_session_t) :: session
        type(lr_session_config_t) :: config
        character(len=:), allocatable :: error_msg
        character(len=:), allocatable :: bad_root
        integer :: stat

        ! Stage an isel archive whose header records the llvm backend (3).
        bad_root = scratch_path('ffc_runtime_376_bad')

        call run('rm -rf '//bad_root//' && mkdir -p '//bad_root//'/host', stat)
        call run('cp '//artifact_root//'/host/ffc-runtime-v2-isel.lrarch '// &
                 bad_root//'/host/ffc-runtime-v2-isel.lrarch && '// &
                 'printf "\\003\\000\\000\\000" | dd of='//bad_root// &
                 '/host/ffc-runtime-v2-isel.lrarch bs=1 seek=12 '// &
                 'conv=notrunc 2>/dev/null', stat)
        if (stat /= 0) then
            print *, 'FAIL: could not stage mismatched archive'
            nfail = nfail + 1
            return
        end if

        config = lr_session_config_t()
        config%backend = LR_SESSION_BACKEND_ISEL
        call liric_session_create(session, error_msg, config)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: session create for mismatch check'
            nfail = nfail + 1
            return
        end if
        if (install_runtime_archive(session, bad_root, &
                                    LR_SESSION_BACKEND_ISEL, 'host', &
                                    error_msg)) then
            print *, 'FAIL: backend-mismatched archive was accepted'
            nfail = nfail + 1
        else
            if (index(error_msg, 'llvm(3)') == 0 .or. &
                index(error_msg, 'isel') == 0) then
                print *, 'FAIL: mismatch error does not name both backends: ', &
                    trim(error_msg)
                nfail = nfail + 1
            end if
        end if
        call destroy(session)
        call run('rm -rf '//bad_root, stat)
    end subroutine check_backend_mismatch

    ! A blank artifact directory is a caller error.
    subroutine check_blank_directory_is_an_error(nfail)
        integer, intent(inout) :: nfail
        type(liric_session_t) :: session
        type(lr_session_config_t) :: config
        character(len=:), allocatable :: error_msg

        config = lr_session_config_t()
        call liric_session_create(session, error_msg, config)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: session create for blank-directory check'
            nfail = nfail + 1
            return
        end if
        if (install_runtime_archive(session, '   ', &
                                    LR_SESSION_BACKEND_ISEL, 'host', &
                                    error_msg)) then
            print *, 'FAIL: a blank archive directory was accepted'
            nfail = nfail + 1
        else if (len_trim(error_msg) == 0) then
            print *, 'FAIL: a blank archive directory failed without a reason'
            nfail = nfail + 1
        end if
        call destroy(session)
    end subroutine check_blank_directory_is_an_error

end subroutine case_test_session_runtime_archive_compiler
