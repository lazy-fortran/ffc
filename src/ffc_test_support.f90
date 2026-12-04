module ffc_test_support
    ! Behavioural test helpers shared across test/test_*.f90.  Each helper
    ! drives FortFront + the direct-session lowerer end to end so individual
    ! test programs only describe the source they want compiled and the
    ! expected behaviour of the resulting executable.
    use fortfront_compiler, only: compiler_frontend_options_t, &
        compiler_frontend_result_t, &
        compile_frontend_from_string, INPUT_MODE_LAZY, INPUT_MODE_STANDARD
    use session_program_lowering, only: lower_program_to_liric_exe, &
        lower_program_to_liric_object
    use, intrinsic :: iso_c_binding, only: c_char, c_funloc, c_funptr, c_int, &
        c_null_char
    implicit none
    private

    character(len=:), allocatable, save :: process_scratch_dir
    character(kind=c_char, len=:), allocatable, save :: process_scratch_rm

    interface
        function c_getpid() result(pid) bind(c, name='getpid')
            import :: c_int
            integer(c_int) :: pid
        end function c_getpid

        function c_atexit(handler) result(status) bind(c, name='atexit')
            import :: c_funptr, c_int
            type(c_funptr), value :: handler
            integer(c_int) :: status
        end function c_atexit

        function c_system(command) result(status) bind(c, name='system')
            import :: c_char, c_int
            character(kind=c_char), intent(in) :: command(*)
            integer(c_int) :: status
        end function c_system
    end interface

    public :: expect_exit_status
    public :: expect_output
    public :: expect_output_matches_gfortran
    public :: expect_output_with_c
    public :: expect_error_contains
    public :: expect_cli_error_contains
    public :: expect_cli_error_on_stderr
    public :: expect_cli_json_error_contains
    public :: expect_cli_no_error
    public :: expect_object_exists
    public :: expect_no_error
    public :: expect_error_absent
    public :: expect_exe_has_symbol
    public :: expect_output_with_stdin
    public :: expect_stderr_and_exit
    public :: expect_eof_stderr_and_exit
    public :: expect_no_leaks
    public :: expect_error_lacks
    ! Lets a test keep the emitted executable and inspect it (#565).
    public :: compile_to_exe
    ! Tests put their artifacts under TMPDIR, which exists on every host.
    public :: scratch_path

contains

    function scratch_path(name) result(path)
        ! Concurrent test processes in different worktrees share TMPDIR, so
        ! every process gets its own directory under it.
        character(len=*), intent(in) :: name
        character(len=:), allocatable :: path

        if (.not. allocated(process_scratch_dir)) call make_process_scratch_dir()
        path = process_scratch_dir//'/'//name
    end function scratch_path

    subroutine make_process_scratch_dir()
        character(len=:), allocatable :: base, dir
        character(len=64) :: suffix
        integer :: temp_length, temp_status, attempt, exit_stat
        integer(c_int) :: registered

        call get_environment_variable('TMPDIR', length=temp_length, &
                                      status=temp_status)
        if (temp_status == 0 .and. temp_length > 0) then
            allocate (character(len=temp_length) :: base)
            call get_environment_variable('TMPDIR', base)
        else
            base = '/tmp'
        end if
        if (len_trim(base) == 0) base = '/tmp'
        exit_stat = 1
        do attempt = 1, 64
            ! The path is embedded in generated sources, so it stays short.
            write (suffix, '(I0,A,I0)') c_getpid(), '_', attempt
            dir = trim(base)//'/ffc'//trim(suffix)
            ! mkdir without -p fails on an existing name, so a claim is unique
            ! even across PID namespaces.
            call execute_command_line('mkdir '''//dir//''' 2>/dev/null', &
                                      exitstat=exit_stat)
            if (exit_stat == 0) exit
        end do
        if (exit_stat /= 0) error stop 'scratch_path: cannot create a directory'
        process_scratch_dir = dir
        process_scratch_rm = 'rm -rf '''//dir//''''//c_null_char
        registered = c_atexit(c_funloc(remove_process_scratch_dir))
    end subroutine make_process_scratch_dir

    subroutine remove_process_scratch_dir() bind(c)
        integer(c_int) :: rm_status

        rm_status = c_system(process_scratch_rm)
    end subroutine remove_process_scratch_dir

    logical function expect_no_leaks(source, stem) result(ok)
        ! Compiles source and runs the executable under valgrind, requiring a
        ! clean memcheck report: no definitely/indirectly lost blocks, no
        ! invalid free, no invalid read or write. This is an ownership oracle
        ! independent of the lowering: it observes the process's actual heap
        ! behaviour rather than the emitted IR. When valgrind is not installed
        ! the check reports success so the suite still runs.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: stem
        character(len=:), allocatable :: error_msg, out_path, exe_path
        integer :: cmd_stat, exit_stat, probe_stat

        ok = .false.
        exe_path = scratch_path('ffc_leak_'//stem)
        call execute_command_line('command -v valgrind > /dev/null 2>&1', &
            exitstat=probe_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0 .or. probe_stat /= 0) then
            print *, 'SKIP: valgrind not available for leak check ', exe_path
            ok = .true.
            return
        end if

        call compile_to_exe(source, exe_path, error_msg)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: ', trim(error_msg)
            call execute_command_line('rm -f '//exe_path)
            return
        end if

        out_path = exe_path//'.vg'
        call execute_command_line('valgrind -q --leak-check=full '// &
            '--errors-for-leak-kinds=definite,indirect --error-exitcode=97 '// &
            exe_path//' > '//out_path//' 2>&1', &
            exitstat=exit_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0) then
            print *, 'FAIL: emitted executable did not run under valgrind: ', &
                exe_path
            call execute_command_line('rm -f '//exe_path//' '//out_path)
            return
        end if
        if (exit_stat == 97) then
            print *, 'FAIL: valgrind reported a memory error for ', exe_path
            call execute_command_line('cat '//out_path)
            call execute_command_line('rm -f '//exe_path//' '//out_path)
            return
        end if
        call execute_command_line('rm -f '//exe_path//' '//out_path)
        ok = .true.
    end function expect_no_leaks

    logical function expect_stderr_and_exit(source, expected, expected_exit, &
            exe_path) result(ok)
        ! Compiles source, runs it capturing combined stdout+stderr, and checks
        ! both that combined output and the exit status. Used for STOP banners,
        ! which gfortran writes to stderr.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: expected
        integer, intent(in) :: expected_exit
        character(len=*), intent(in) :: exe_path
        character(len=:), allocatable :: error_msg, actual, out_path
        integer :: cmd_stat, exit_stat

        ok = .false.
        call compile_to_exe(source, exe_path, error_msg)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: ', trim(error_msg)
            call execute_command_line('rm -f '//exe_path)
            return
        end if

        out_path = exe_path//'.out'
        call execute_command_line(exe_path//' > '//out_path//' 2>&1', &
            exitstat=exit_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0) then
            print *, 'FAIL: emitted executable did not run: ', exe_path
            call execute_command_line('rm -f '//exe_path//' '//out_path)
            return
        end if
        if (exit_stat /= expected_exit) then
            print *, 'FAIL: exit status ', exit_stat, ' expected ', expected_exit
            call execute_command_line('rm -f '//exe_path//' '//out_path)
            return
        end if

        call read_file(out_path, actual)
        call execute_command_line('rm -f '//exe_path//' '//out_path)
        if (.not. allocated(actual)) then
            print *, 'FAIL: could not read output of ', exe_path
            return
        end if
        if (actual /= expected) then
            print *, 'FAIL: output mismatch'
            print *, '  expected: ', expected
            print *, '  actual:   ', actual
            return
        end if
        ok = .true.
    end function expect_stderr_and_exit

    logical function expect_eof_stderr_and_exit(source, expected, expected_exit, &
            exe_path) result(ok)
        ! Like expect_stderr_and_exit but redirects stdin from /dev/null, so a
        ! PAUSE (which reads stdin) sees end-of-input and terminates exactly as
        ! the conformance gauntlet runs it.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: expected
        integer, intent(in) :: expected_exit
        character(len=*), intent(in) :: exe_path
        character(len=:), allocatable :: error_msg, actual, out_path
        integer :: cmd_stat, exit_stat

        ok = .false.
        call compile_to_exe(source, exe_path, error_msg)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: ', trim(error_msg)
            call execute_command_line('rm -f '//exe_path)
            return
        end if

        out_path = exe_path//'.out'
        call execute_command_line(exe_path//' > '//out_path//' 2>&1 < /dev/null', &
            exitstat=exit_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0) then
            print *, 'FAIL: emitted executable did not run: ', exe_path
            call execute_command_line('rm -f '//exe_path//' '//out_path)
            return
        end if
        if (exit_stat /= expected_exit) then
            print *, 'FAIL: exit status ', exit_stat, ' expected ', expected_exit
            call execute_command_line('rm -f '//exe_path//' '//out_path)
            return
        end if

        call read_file(out_path, actual)
        call execute_command_line('rm -f '//exe_path//' '//out_path)
        if (.not. allocated(actual)) then
            print *, 'FAIL: could not read output of ', exe_path
            return
        end if
        if (actual /= expected) then
            print *, 'FAIL: output mismatch'
            print *, '  expected: ', expected
            print *, '  actual:   ', actual
            return
        end if
        ok = .true.
    end function expect_eof_stderr_and_exit

    logical function expect_exe_has_symbol(source, object_path, symbol, defined) &
            result(ok)
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: object_path
        character(len=*), intent(in) :: symbol
        logical, intent(in), optional :: defined
        character(len=:), allocatable :: error_msg, inspect_path, object_format
        character(len=:), allocatable :: native_symbol
        character(len=1024) :: line, name
        character(len=1) :: kind
        type(compiler_frontend_options_t) :: options
        type(compiler_frontend_result_t) :: frontend_result
        integer :: stat, cmd_stat, unit, io_stat
        logical :: require_definition, symbol_defined

        ok = .false.
        options = compiler_frontend_options_t()
        options%run_semantics = .true.
        options%input_mode = INPUT_MODE_STANDARD
        call compile_frontend_from_string(source, frontend_result, options)
        if (.not. frontend_result%success()) then
            print *, 'FAIL: FortFront rejected source: ', &
                trim(frontend_result%diagnostic_text)
            return
        end if
        call execute_command_line('rm -f '//object_path)
        call lower_program_to_liric_object(frontend_result%arena, &
            frontend_result%root_index, &
            object_path, error_msg)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: object lowering failed: ', trim(error_msg)
            call execute_command_line('rm -f '//object_path)
            return
        end if

        inspect_path = object_path//'.symbols'
        call execute_command_line('file -b '//object_path//' > '//inspect_path, &
            exitstat=stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0 .or. stat /= 0) then
            print *, 'FAIL: could not identify object format: ', object_path
            call execute_command_line('rm -f '//object_path//' '//inspect_path)
            return
        end if
        object_format = read_text_file(inspect_path)
        native_symbol = symbol
        ! Mach-O adds one underscore to the linkage name.
        if (index(object_format, 'Mach-O') == 1) then
            native_symbol = '_'//symbol
        else if (index(object_format, 'ELF') /= 1) then
            print *, 'FAIL: unsupported object format: ', trim(object_format)
            call execute_command_line('rm -f '//object_path//' '//inspect_path)
            return
        end if
        require_definition = .true.
        if (present(defined)) require_definition = defined

        call execute_command_line('nm -P '//object_path//' > '//inspect_path, &
            exitstat=stat, cmdstat=cmd_stat)
        call execute_command_line('rm -f '//object_path)
        if (cmd_stat /= 0 .or. stat /= 0) then
            print *, 'FAIL: could not run nm on ', object_path
            call execute_command_line('rm -f '//inspect_path)
            return
        end if
        open (newunit=unit, file=inspect_path, status='old', action='read', &
            iostat=io_stat)
        if (io_stat == 0) then
            do
                read (unit, '(A)', iostat=io_stat) line
                if (io_stat /= 0) exit
                read (line, *, iostat=io_stat) name, kind
                if (io_stat /= 0) cycle
                if (trim(name) /= native_symbol) cycle
                select case (kind)
                case ('U', 'w', 'v')
                    symbol_defined = .false.
                case ('A', 'a', 'B', 'b', 'C', 'c', 'D', 'd', 'G', 'g', &
                        'I', 'i', 'N', 'n', 'R', 'r', 'S', 's', 'T', 't', &
                        'u', 'V', 'W')
                    symbol_defined = .true.
                case default
                    cycle
                end select
                if (symbol_defined .eqv. require_definition) then
                    ok = .true.
                    exit
                end if
            end do
            close (unit)
        end if
        call execute_command_line('rm -f '//inspect_path)
        if (.not. ok) then
            print *, 'FAIL: symbol not found in object: ', symbol
        end if
    end function expect_exe_has_symbol

    logical function expect_exit_status(source, expected, exe_path, input_mode) &
            result(ok)
        character(len=*), intent(in) :: source
        integer, intent(in) :: expected
        character(len=*), intent(in) :: exe_path
        integer, intent(in), optional :: input_mode
        character(len=:), allocatable :: error_msg
        integer :: exit_stat, cmd_stat

        ok = .false.
        if (present(input_mode)) then
            call compile_to_exe(source, exe_path, error_msg, input_mode)
        else
            call compile_to_exe(source, exe_path, error_msg)
        end if
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: ', trim(error_msg)
            call execute_command_line('rm -f '//exe_path)
            return
        end if

        call execute_command_line(exe_path, exitstat=exit_stat, cmdstat=cmd_stat)
        call execute_command_line('rm -f '//exe_path)
        if (cmd_stat /= 0) then
            print *, 'FAIL: emitted executable did not run: ', exe_path
            return
        end if
        if (exit_stat /= expected) then
            print *, 'FAIL: exit status ', exit_stat, ' expected ', expected
            return
        end if
        ok = .true.
    end function expect_exit_status

    logical function expect_output(source, expected, exe_path) result(ok)
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: expected
        character(len=*), intent(in) :: exe_path
        character(len=:), allocatable :: error_msg
        character(len=:), allocatable :: actual
        integer :: cmd_stat
        integer :: exit_stat
        character(len=:), allocatable :: stdout_path

        ok = .false.
        call compile_to_exe(source, exe_path, error_msg)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: ', trim(error_msg)
            call execute_command_line('rm -f '//exe_path)
            return
        end if

        stdout_path = exe_path//'.out'
        call execute_command_line(exe_path//' > '//stdout_path, &
            exitstat=exit_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0) then
            print *, 'FAIL: emitted executable did not run: ', exe_path
            call execute_command_line('rm -f '//exe_path//' '//stdout_path)
            return
        end if
        if (exit_stat /= 0) then
            print *, 'FAIL: emitted executable exited with status ', exit_stat
            return
        end if

        call read_file(stdout_path, actual)
        if (.not. allocated(actual)) then
            print *, 'FAIL: could not read output of ', exe_path
            return
        end if
        if (actual /= expected) then
            print *, 'FAIL: output mismatch'
            print *, '  expected: ', expected
            print *, '  actual:   ', actual
            return
        end if
        call execute_command_line('rm -f '//exe_path//' '//stdout_path)
        ok = .true.
    end function expect_output

    logical function expect_output_with_c(source, c_source, expected, stem) &
            result(ok)
        ! Links the Fortran program with a C translation unit compiled by the
        ! system C compiler, so interoperability is checked against C's own
        ! calling convention and struct layout.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: c_source
        character(len=*), intent(in) :: expected
        character(len=*), intent(in) :: stem
        character(len=:), allocatable :: base, error_msg, actual
        integer :: exit_stat, cmd_stat

        ok = .false.
        base = scratch_path('ffc_c_'//trim(stem))
        if (.not. write_source_file(base//'.c', c_source)) return
        call execute_command_line('cc -c '//base//'.c -o '//base//'.o', &
            exitstat=exit_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0 .or. exit_stat /= 0) then
            print *, 'FAIL[', trim(stem), ']: C compiler rejected source'
            return
        end if
        call compile_to_exe(source, base//'.exe', error_msg, &
                            link_objects=[base//'.o'])
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL[', trim(stem), ']: ', trim(error_msg)
            return
        end if
        call execute_command_line(base//'.exe > '//base//'.out', &
            exitstat=exit_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0 .or. exit_stat /= 0) then
            print *, 'FAIL[', trim(stem), ']: executable exited with status ', &
                exit_stat
            return
        end if
        call read_file(base//'.out', actual)
        if (.not. allocated(actual)) then
            print *, 'FAIL[', trim(stem), ']: could not read output'
            return
        end if
        if (actual /= expected) then
            print *, 'FAIL[', trim(stem), ']: output mismatch'
            print *, '  expected: ', expected
            print *, '  actual:   ', actual
            return
        end if
        call execute_command_line('rm -f '//base//'.c '//base//'.o '// &
            base//'.exe '//base//'.out')
        ok = .true.
    end function expect_output_with_c

    logical function expect_output_matches_gfortran(source, stem) result(ok)
        ! Compile and run one source through both independent frontends.  The
        ! emitted programs must agree on both status and stdout.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: stem
        character(len=:), allocatable :: base, source_path, ffc_exe
        character(len=:), allocatable :: gfortran_exe, ffc_out, gfortran_out
        character(len=:), allocatable :: error_msg
        integer :: unit, ffc_status, gfortran_status, cmd_stat, diff_status

        ok = .false.
        base = scratch_path('ffc_gfortran_'//trim(stem))
        source_path = base//'.f90'
        ffc_exe = base//'.ffc'
        gfortran_exe = base//'.gfortran'
        ffc_out = base//'.ffc.out'
        gfortran_out = base//'.gfortran.out'

        call compile_to_exe(source, ffc_exe, error_msg)
        if (allocated(error_msg)) then
            if (len_trim(error_msg) > 0) then
                print *, 'FAIL[', trim(stem), ']: ', trim(error_msg)
                call execute_command_line('rm -f '//base//'*')
                return
            end if
        end if

        open (newunit=unit, file=source_path, status='replace', action='write', &
            iostat=cmd_stat)
        if (cmd_stat /= 0) then
            print *, 'FAIL[', trim(stem), ']: could not write gfortran source'
            call execute_command_line('rm -f '//base//'*')
            return
        end if
        write (unit, '(A)') source
        close (unit)

        call execute_command_line('gfortran -ffree-line-length-none -std=f2018 -w '//source_path// &
            ' -o '//gfortran_exe, exitstat=gfortran_status, cmdstat=cmd_stat)
        if (cmd_stat /= 0) then
            print *, 'FAIL[', trim(stem), ']: gfortran rejected source'
            call execute_command_line('rm -f '//base//'*')
            return
        end if
        if (gfortran_status /= 0) then
            print *, 'FAIL[', trim(stem), ']: gfortran rejected source'
            call execute_command_line('rm -f '//base//'*')
            return
        end if

        call execute_command_line(ffc_exe//' > '//ffc_out//' 2>&1', &
            exitstat=ffc_status, cmdstat=cmd_stat)
        call execute_command_line(gfortran_exe//' > '//gfortran_out//' 2>&1', &
            exitstat=gfortran_status, cmdstat=cmd_stat)
        if (cmd_stat /= 0) then
            print *, 'FAIL[', trim(stem), ']: gfortran executable did not run'
            call execute_command_line('rm -f '//base//'*')
            return
        end if
        if (ffc_status /= gfortran_status) then
            print *, 'FAIL[', trim(stem), ']: exit status differs from gfortran', &
                ffc_status, gfortran_status
            call execute_command_line('rm -f '//base//'*')
            return
        end if
        if (ffc_status /= 0) then
            print *, 'FAIL[', trim(stem), ']: both executables failed'
            call execute_command_line('rm -f '//base//'*')
            return
        end if

        call execute_command_line('diff -u '//ffc_out//' '//gfortran_out, &
            exitstat=diff_status, cmdstat=cmd_stat)
        if (cmd_stat /= 0) then
            print *, 'FAIL[', trim(stem), ']: could not compare output with gfortran'
            call execute_command_line('rm -f '//base//'*')
            return
        end if
        if (diff_status /= 0) then
            print *, 'FAIL[', trim(stem), ']: output differs from gfortran'
            call execute_command_line('rm -f '//base//'*')
            return
        end if

        call execute_command_line('rm -f '//base//'*')
        ok = .true.
    end function expect_output_matches_gfortran

    logical function expect_output_with_stdin(source, stdin_input, expected, exe_path) result(ok)
        ! Like expect_output but pipes stdin_input to the executable via echo.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: stdin_input
        character(len=*), intent(in) :: expected
        character(len=*), intent(in) :: exe_path
        character(len=:), allocatable :: error_msg
        character(len=:), allocatable :: actual
        character(len=:), allocatable :: stdout_path
        integer :: cmd_stat
        integer :: exit_stat

        ok = .false.
        call compile_to_exe(source, exe_path, error_msg)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: ', trim(error_msg)
            call execute_command_line('rm -f '//exe_path)
            return
        end if

        stdout_path = exe_path//'.out'
        call execute_command_line("echo '"//stdin_input//"' | "//exe_path// &
            " > "//stdout_path, &
            exitstat=exit_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0) then
            print *, 'FAIL: emitted executable did not run: ', exe_path
            call execute_command_line('rm -f '//exe_path//' '//stdout_path)
            return
        end if
        if (exit_stat /= 0) then
            print *, 'FAIL: emitted executable exited with status ', exit_stat
            call execute_command_line('rm -f '//exe_path//' '//stdout_path)
            return
        end if

        call read_file(stdout_path, actual)
        call execute_command_line('rm -f '//exe_path//' '//stdout_path)
        if (.not. allocated(actual)) then
            print *, 'FAIL: could not read output of ', exe_path
            return
        end if
        if (actual /= expected) then
            print *, 'FAIL: output mismatch'
            print *, '  expected: ', expected
            print *, '  actual:   ', actual
            return
        end if
        ok = .true.
    end function expect_output_with_stdin

    logical function expect_error_contains(source, fragment, exe_path) result(ok)
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: fragment
        character(len=*), intent(in) :: exe_path
        character(len=:), allocatable :: error_msg

        ok = .false.
        call compile_to_exe(source, exe_path, error_msg)
        call execute_command_line('rm -f '//exe_path)
        if (len_trim(error_msg) == 0) then
            print *, 'FAIL: unsupported source lowered without diagnostic'
            return
        end if
        if (index(error_msg, fragment) == 0) then
            print *, 'FAIL: diagnostic did not contain "', fragment, '"'
            print *, '  actual: ', trim(error_msg)
            return
        end if
        ok = .true.
    end function expect_error_contains

    ! Compiles source and checks that no diagnostic containing fragment is
    ! emitted. Used where a rejection rule must stop firing but the program
    ! still exercises unrelated unimplemented lowering (#620).
    logical function expect_error_lacks(source, fragment, exe_path) result(ok)
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: fragment
        character(len=*), intent(in) :: exe_path
        character(len=:), allocatable :: error_msg

        ok = .false.
        call compile_to_exe(source, exe_path, error_msg)
        call execute_command_line('rm -f '//exe_path)
        if (len_trim(error_msg) > 0) then
            if (index(error_msg, fragment) > 0) then
                print *, 'FAIL: unexpected diagnostic: ', trim(error_msg)
                return
            end if
        end if
        ok = .true.
    end function expect_error_lacks

    logical function expect_cli_error_contains(source, fragment, stem) result(ok)
        ! Tests the CLI binary (ffc) directly for unsupported-source diagnostics.
        ! Each migrated test that calls this helper uses a unique stem so the
        ! temporary files do not collide across test programs.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: fragment
        character(len=*), intent(in) :: stem
        character(len=:), allocatable :: output
        character(len=:), allocatable :: source_path
        character(len=:), allocatable :: stdout_text
        character(len=:), allocatable :: stderr_text
        integer :: exit_stat
        integer :: cmd_stat

        ok = .false.
        call run_cli_with_streams(source, stem, '', source_path, &
            stdout_text, stderr_text, exit_stat, cmd_stat)
        output = stdout_text//stderr_text

        if (cmd_stat /= 0) then
            print *, 'FAIL: ffc CLI command could not be executed'
            return
        end if
        if (exit_stat == 0) then
            print *, 'FAIL: unsupported source CLI exited successfully'
            return
        end if
        if (index(output, fragment) == 0) then
            print *, 'FAIL: expected CLI diagnostic substring "', fragment, '"'
            print *, '  got: ', trim(output)
            return
        end if
        if (index(output, trim(source_path)//':') == 0 .or. &
            index(output, ': error: ') == 0) then
            print *, 'FAIL: expected CLI source-location diagnostic, got: ', &
                trim(output)
            return
        end if

        ok = .true.
    end function expect_cli_error_contains

    logical function expect_cli_error_on_stderr(source, fragment, stem) result(ok)
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: fragment
        character(len=*), intent(in) :: stem
        character(len=:), allocatable :: source_path
        character(len=:), allocatable :: stdout_text
        character(len=:), allocatable :: stderr_text
        integer :: exit_stat
        integer :: cmd_stat

        ok = .false.
        call run_cli_with_streams(source, stem, '', source_path, &
            stdout_text, stderr_text, exit_stat, cmd_stat)

        if (cmd_stat /= 0) then
            print *, 'FAIL: ffc CLI command could not be executed'
            return
        end if
        if (exit_stat == 0) then
            print *, 'FAIL: unsupported source CLI exited successfully'
            return
        end if
        if (len_trim(stdout_text) /= 0) then
            print *, 'FAIL: expected clean stdout, got: ', trim(stdout_text)
            return
        end if
        if (index(stderr_text, trim(source_path)//':') == 0) then
            print *, 'FAIL: expected source path in stderr, got: ', &
                trim(stderr_text)
            return
        end if
        if (index(stderr_text, ': error: ') == 0) then
            print *, 'FAIL: expected error severity in stderr, got: ', &
                trim(stderr_text)
            return
        end if
        if (index(stderr_text, fragment) == 0) then
            print *, 'FAIL: expected CLI diagnostic substring "', fragment, '"'
            print *, '  got: ', trim(stderr_text)
            return
        end if
        if (index(stderr_text, 'STOP') > 0) then
            print *, 'FAIL: expected quiet compiler exit, got: ', &
                trim(stderr_text)
            return
        end if

        ok = .true.
    end function expect_cli_error_on_stderr

    logical function expect_cli_json_error_contains(source, fragment, stem) &
            result(ok)
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: fragment
        character(len=*), intent(in) :: stem
        character(len=:), allocatable :: source_path
        character(len=:), allocatable :: stdout_text
        character(len=:), allocatable :: stderr_text
        integer :: exit_stat
        integer :: cmd_stat

        ok = .false.
        call run_cli_with_streams(source, stem, '--json', source_path, &
            stdout_text, stderr_text, exit_stat, cmd_stat)

        if (cmd_stat /= 0) then
            print *, 'FAIL: ffc CLI command could not be executed'
            return
        end if
        if (exit_stat == 0) then
            print *, 'FAIL: unsupported source CLI exited successfully'
            return
        end if
        if (len_trim(stdout_text) /= 0) then
            print *, 'FAIL: expected clean stdout, got: ', trim(stdout_text)
            return
        end if
        if (.not. json_diagnostic_has_fields(stderr_text, source_path, &
            fragment)) return
        if (index(stderr_text, 'STOP') > 0) then
            print *, 'FAIL: expected quiet compiler exit, got: ', &
                trim(stderr_text)
            return
        end if

        ok = .true.
    end function expect_cli_json_error_contains

    logical function json_diagnostic_has_fields(stderr_text, source_path, &
            fragment) result(ok)
        character(len=*), intent(in) :: stderr_text
        character(len=*), intent(in) :: source_path
        character(len=*), intent(in) :: fragment

        ok = .false.
        if (index(stderr_text, '[{') == 0 .or. index(stderr_text, '}]') == 0) then
            print *, 'FAIL: expected JSON diagnostic array, got: ', &
                trim(stderr_text)
            return
        end if
        if (index(stderr_text, '"file":"'//trim(source_path)//'"') == 0) then
            print *, 'FAIL: expected JSON file field, got: ', trim(stderr_text)
            return
        end if
        if (index(stderr_text, '"line":') == 0 .or. &
            index(stderr_text, '"column":') == 0) then
            print *, 'FAIL: expected JSON location fields, got: ', &
                trim(stderr_text)
            return
        end if
        if (index(stderr_text, '"severity":"error"') == 0) then
            print *, 'FAIL: expected JSON severity field, got: ', &
                trim(stderr_text)
            return
        end if
        if (index(stderr_text, fragment) == 0) then
            print *, 'FAIL: expected JSON diagnostic substring "', fragment, '"'
            print *, '  got: ', trim(stderr_text)
            return
        end if

        ok = .true.
    end function json_diagnostic_has_fields

    subroutine run_cli_with_streams(source, stem, extra_args, source_path, &
            stdout_text, stderr_text, exit_stat, cmd_stat)
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: stem
        character(len=*), intent(in) :: extra_args
        character(len=:), allocatable, intent(out) :: source_path
        character(len=:), allocatable, intent(out) :: stdout_text
        character(len=:), allocatable, intent(out) :: stderr_text
        integer, intent(out) :: exit_stat
        integer, intent(out) :: cmd_stat
        character(len=:), allocatable :: command
        character(len=:), allocatable :: stdout_path
        character(len=:), allocatable :: stderr_path
        character(len=:), allocatable :: exe_path

        source_path = stem//'.f90'
        stdout_path = stem//'.stdout'
        stderr_path = stem//'.stderr'
        exe_path = stem//'.exe'
        stdout_text = ''
        stderr_text = ''
        exit_stat = -1
        cmd_stat = -1
        call execute_command_line('rm -f '//source_path//' '//stdout_path//' '// &
            stderr_path//' '//exe_path)
        if (.not. write_source_file(source_path, source)) return

        command = "sh -c 'exe=$(ls -t build/*/app/ffc build/fo/bin/ffc "// &
            "2>/dev/null | head -n 1); "// &
            "test -n ""$exe"" && ""$exe"" "//trim(extra_args)//' '// &
            source_path//' -o '//exe_path//' > '//stdout_path//' 2> '// &
            stderr_path//"'"
        call execute_command_line(command, exitstat=exit_stat, cmdstat=cmd_stat)
        stdout_text = read_text_file(stdout_path)
        stderr_text = read_text_file(stderr_path)
        call execute_command_line('rm -f '//source_path//' '//stdout_path//' '// &
            stderr_path//' '//exe_path)
    end subroutine run_cli_with_streams

    logical function expect_cli_no_error(source, stem, flags) result(ok)
        ! Invokes the CLI binary and checks that compilation succeeds.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: stem
        character(len=*), intent(in), optional :: flags
        character(len=:), allocatable :: extra
        character(len=:), allocatable :: output
        character(len=:), allocatable :: command
        character(len=:), allocatable :: source_path
        character(len=:), allocatable :: output_path
        character(len=:), allocatable :: exe_path
        integer :: exit_stat
        integer :: cmd_stat

        ok = .false.
        source_path = stem//'.f90'
        output_path = stem//'.out'
        exe_path = stem//'.exe'
        call execute_command_line('rm -f '//source_path//' '//output_path//' '// &
            exe_path)
        if (.not. write_source_file(source_path, source)) return
        extra = ''
        if (present(flags)) extra = ' '//trim(flags)

        command = "sh -c 'exe=$(ls -t build/*/app/ffc build/fo/bin/ffc "// &
            "2>/dev/null | head -n 1); "// &
            "test -n ""$exe"" && ""$exe"" "// &
            source_path//extra//' -o '//exe_path//' > '//output_path//" 2>&1'"
        call execute_command_line(command, exitstat=exit_stat, cmdstat=cmd_stat)
        output = read_text_file(output_path)
        call execute_command_line('rm -f '//source_path//' '//output_path//' '// &
            exe_path)

        if (cmd_stat /= 0) then
            print *, 'FAIL: ffc CLI command could not be executed'
            return
        end if
        if (exit_stat /= 0) then
            print *, 'FAIL: expected CLI success, got exit code ', exit_stat
            print *, '  output: ', trim(output)
            return
        end if
        ok = .true.
    end function expect_cli_no_error

    logical function expect_object_exists(source, object_path) result(ok)
        ! Compiles source and checks that a non-empty object file was emitted.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: object_path
        character(len=:), allocatable :: error_msg
        integer :: object_size
        logical :: object_exists

        ok = .false.
        call compile_to_exe(source, object_path, error_msg)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: object lowering failed: ', trim(error_msg)
            call execute_command_line('rm -f '//object_path)
            return
        end if

        inquire (file=object_path, exist=object_exists, size=object_size)
        call execute_command_line('rm -f '//object_path)

        if (.not. object_exists .or. object_size <= 0) then
            print *, 'FAIL: expected non-empty object file at ', object_path
            return
        end if

        ok = .true.
    end function expect_object_exists

    logical function expect_no_error(source, exe_path) result(ok)
        ! Compiles source and checks that lowering succeeds without errors.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: exe_path
        character(len=:), allocatable :: error_msg

        ok = .false.
        call compile_to_exe(source, exe_path, error_msg)
        call execute_command_line('rm -f '//exe_path)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL: expected no error, got: ', trim(error_msg)
            return
        end if
        ok = .true.
    end function expect_no_error

    logical function expect_error_absent(source, fragment, exe_path) result(ok)
        ! Compiles source and checks that no diagnostic mentions fragment.
        ! Unrelated diagnostics are tolerated, so the check stays a targeted
        ! oracle for one rejection rule.
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: fragment
        character(len=*), intent(in) :: exe_path
        character(len=:), allocatable :: error_msg

        ok = .true.
        call compile_to_exe(source, exe_path, error_msg)
        call execute_command_line('rm -f '//exe_path)
        if (len_trim(error_msg) == 0) return
        if (index(error_msg, fragment) == 0) return
        print *, 'FAIL: diagnostic wrongly reported "', fragment, '"'
        print *, '  actual: ', trim(error_msg)
        ok = .false.
    end function expect_error_absent

    logical function write_source_file(path, source)
        character(len=*), intent(in) :: path
        character(len=*), intent(in) :: source
        integer :: unit
        integer :: io_stat

        write_source_file = .false.
        open (newunit=unit, file=path, status='replace', action='write', &
            iostat=io_stat)
        if (io_stat /= 0) then
            print *, 'FAIL: could not create source file ', path
            return
        end if

        write (unit, '(A)', iostat=io_stat) source
        close (unit)
        if (io_stat /= 0) then
            print *, 'FAIL: could not write source file ', path
            return
        end if

        write_source_file = .true.
    end function write_source_file

    function read_text_file(path) result(text)
        character(len=*), intent(in) :: path
        character(len=:), allocatable :: text
        character(len=512) :: line
        integer :: unit
        integer :: io_stat

        text = ''
        open (newunit=unit, file=path, status='old', action='read', &
            iostat=io_stat)
        if (io_stat /= 0) return

        do
            read (unit, '(A)', iostat=io_stat) line
            if (io_stat /= 0) exit
            text = text//trim(line)//new_line('a')
        end do
        close (unit)
    end function read_text_file

    subroutine compile_to_exe(source, exe_path, error_msg, input_mode, &
                              link_objects)
        character(len=*), intent(in) :: source
        character(len=*), intent(in) :: exe_path
        character(len=:), allocatable, intent(out) :: error_msg
        integer, intent(in), optional :: input_mode
        character(len=*), intent(in), optional :: link_objects(:)
        type(compiler_frontend_options_t) :: options
        type(compiler_frontend_result_t) :: frontend_result

        options = compiler_frontend_options_t()
        options%run_semantics = .true.
        options%input_mode = INPUT_MODE_STANDARD
        if (present(input_mode)) options%input_mode = input_mode

        call compile_frontend_from_string(source, frontend_result, options)
        if (.not. frontend_result%success()) then
            error_msg = 'FortFront rejected source: '// &
                trim(frontend_result%diagnostic_text)
            return
        end if

        call execute_command_line('rm -f '//exe_path)
        call lower_program_to_liric_exe(frontend_result%arena, &
            frontend_result%root_index, exe_path, &
            error_msg, link_objects=link_objects)
    end subroutine compile_to_exe

    subroutine read_file(path, contents)
        character(len=*), intent(in) :: path
        character(len=:), allocatable, intent(out) :: contents
        integer :: unit, io_stat
        character(len=4096) :: buffer
        integer :: bytes

        open (newunit=unit, file=path, status='old', action='read', &
            access='stream', form='unformatted', iostat=io_stat)
        if (io_stat /= 0) return
        inquire (unit=unit, size=bytes)
        if (bytes <= 0) then
            allocate (character(len=0) :: contents)
            close (unit)
            return
        end if
        if (bytes > len(buffer)) bytes = len(buffer)
        read (unit, iostat=io_stat) buffer(1:bytes)
        close (unit)
        if (io_stat /= 0) return
        contents = buffer(1:bytes)
    end subroutine read_file

end module ffc_test_support
