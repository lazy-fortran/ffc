module suite_cases
    !! The programs of a suite with their files and options, from what the suite itself says about them.
    use fortstd_string, only: string_list_t, split, starts_with, ends_with, contains_str, to_lower
    use fortstd_system, only: file_exists
    use test_tools, only: read_file, read_blocks, block_t, files_in, fail
    implicit none
    private
    public :: read_cases, words_of

    character(*), parameter :: LINE_END = new_line('a')
    character(*), parameter :: ENDINGS(8) = [character(len=4) :: '.f90', '.F90', '.f', '.F', '.f03', '.f08', '.f95', '.for']

    type, public :: case_t
        character(len=:), allocatable :: name
        character(len=:), allocatable :: folder      ! of the files
        character(len=:), allocatable :: text        ! of the program, if it is no file
        type(string_list_t) :: files                 ! in the order of translation
        type(string_list_t) :: options               ! for gfortran
        logical :: is_run = .true.                   ! otherwise it is only translated
        logical :: may_fail = .false.                ! it ends with an error, and any status but 0 is right
        logical :: is_judged_by_itself = .false.     ! gfortran need not know it: right is an end without error
    end type case_t

contains

    subroutine read_cases(suite, folder, cases)
        character(*), intent(in) :: suite, folder
        type(case_t), allocatable, intent(out) :: cases(:)
        integer :: n
        allocate (cases(20000))
        n = 0
        select case (suite)
        case ('programs')
            call read_collection(folder, cases, n)
        case ('gcc')
            call read_gcc(folder, cases, n)
        case ('lfortran')
            call read_lfortran(folder, cases, n)
        case default
            call fail('unknown suite ' // suite)
        end select
        cases = cases(:n)
    end subroutine read_cases

    subroutine read_collection(folder, cases, n)
        !! Of FortFront: blocks `--- program: NAME`. A block `--- part` or another one behind it does not belong to the program.
        character(*), intent(in) :: folder
        type(case_t), intent(inout) :: cases(:)
        integer, intent(inout) :: n
        character(*), parameter :: BEGINNING = 'program: '
        type(string_list_t) :: names
        type(block_t), allocatable :: blocks(:)
        integer :: i, k
        call files_in(folder, '.txt', names)
        do i = 1, names%n
            call read_blocks(folder // '/' // names%items(i)%s, blocks)
            do k = 1, size(blocks)
                if (.not. starts_with(blocks(k)%title, BEGINNING)) cycle
                n = n + 1
                cases(n)%name = names%items(i)%s(:len(names%items(i)%s) - 4) // ': ' // blocks(k)%title(len(BEGINNING) + 1:)
                cases(n)%folder = folder
                cases(n)%text = blocks(k)%text // LINE_END
                call cases(n)%options%push('-fcoarray=single')
            end do
        end do
    end subroutine read_collection

    subroutine read_gcc(folder, cases, n)
        !! `gfortran.dg`: directives of DejaGnu in comments.
        character(*), intent(in) :: folder
        type(case_t), intent(inout) :: cases(:)
        integer, intent(inout) :: n
        type(string_list_t) :: names, lines, values, helpers
        character(len=:), allocatable :: text, line, name, name_only
        integer :: i, k, m, at
        call files_in(folder, '', names, with_folders=.true.)
        do i = 1, names%n
            name = names%items(i)%s
            if (.not. is_fortran(name)) cycle
            call read_file(folder // '/' // name, text)
            if (.not. contains_str(text, 'dg-do') .and. contains_str(text, 'dg-lto-do')) cycle
            at = index(name, '/', back=.true.)
            name_only = name(at + 1:)
            n = n + 1
            associate (this => cases(n))
                this%name = name
                this%folder = folder // '/' // name(:max(0, at - 1))
                this%is_run = .false.
                helpers = string_list_t()
                if (starts_with(name, 'gomp/')) call this%options%push('-fopenmp')
                if (starts_with(name, 'goacc/')) call this%options%push('-fopenacc')
                if (.not. contains_str(text, 'dg-options')) call this%options%push('-pedantic-errors')
                lines = split(text, LINE_END)
                do k = 1, lines%n
                    line = lines%items(k)%s
                    if (.not. contains_str(line, 'dg-')) cycle
                    if (contains_str(line, 'dg-do ')) this%is_run = contains_str(line, ' run')
                    if (contains_str(line, 'dg-shouldfail')) this%may_fail = .true.
                    if (contains_str(line, 'dg-options') .or. contains_str(line, 'dg-additional-options')) then
                        if (contains_str(line, 'additional') .and. contains_str(line, 'target')) cycle
                        call words_of(quoted(line), values)
                        do m = 1, values%n
                            if (is_for_language(values%items(m)%s)) call this%options%push(values%items(m)%s)
                        end do
                    else if (contains_str(line, 'dg-additional-sources') .or. contains_str(line, 'dg-compile-aux-modules')) then
                        call words_of(quoted(line), values)
                        do m = 1, values%n
                            if (contains_str(line, 'aux-modules')) then
                                call this%files%push(values%items(m)%s)
                            else
                                call helpers%push(values%items(m)%s)
                            end if
                        end do
                    end if
                end do
                call this%files%push(name_only)
                do m = 1, helpers%n
                    call this%files%push(helpers%items(m)%s)
                end do
                if (contains_str(text, 'fcoarray=lib') .or. contains_str(name, 'coarray')) call this%options%push('-fcoarray=single')
            end associate
        end do
    end subroutine read_gcc

    pure function quoted(line) result(part)
        !! Between the first and the last quotation mark, or the word behind the directive.
        character(*), intent(in) :: line
        character(len=:), allocatable :: part
        integer :: first, last
        first = index(line, '"')
        last = index(line, '"', back=.true.)
        if (first == 0 .or. last == first) then
            first = index(line, 'dg-')
            first = first + scan(line(first:), ' ') - 1
            last = first + scan(line(first:) // '}', '}') - 1
        end if
        part = line(first + 1:last - 1)
    end function quoted

    pure logical function is_for_language(option)
        !! Options for warnings, for dumps and for the optimiser say nothing about the program.
        character(*), intent(in) :: option
        is_for_language = starts_with(option, '-std=') .or. starts_with(option, '-fopen') .or. starts_with(option, '-D') .or. &
            starts_with(option, '-U') .or. starts_with(option, '-I') .or. option == '-cpp' .or. option == '-pedantic-errors' .or. &
            option == '-w' .or. starts_with(option, '-fno-automatic') .or. starts_with(option, '-frecursive') .or. &
            starts_with(option, '-fdefault-') .or. starts_with(option, '-finteger-') .or. starts_with(option, '-freal-') .or. &
            starts_with(option, '-fdec') .or. starts_with(option, '-ffree-') .or. starts_with(option, '-ffixed-') .or. &
            starts_with(option, '-fcheck') .or. starts_with(option, '-fbounds') .or. starts_with(option, '-finit-') .or. &
            starts_with(option, '-fimplicit') .or. starts_with(option, '-fcray') .or. starts_with(option, '-fall-intrin') .or. &
            starts_with(option, '-fallow') .or. starts_with(option, '-fbackslash') .or. starts_with(option, '-fdollar') .or. &
            starts_with(option, '-fno-realloc') .or. starts_with(option, '-fconvert') .or. starts_with(option, '-frecord') .or. &
            starts_with(option, '-fsign') .or. starts_with(option, '-fno-sign') .or. starts_with(option, '-fmodule-private') .or. &
            starts_with(option, '-funsigned') .or. starts_with(option, '-fno-range') .or. starts_with(option, '-fd-lines') .or. &
            starts_with(option, '-ffpe') .or. starts_with(option, '-fcoarray=single') .or. starts_with(option, '-fmax-')
    end function is_for_language

    subroutine read_lfortran(folder, cases, n)
        !! `integration_tests`: the calls RUN(NAME ... LABELS ...) in CMakeLists.txt.
        character(*), intent(in) :: folder
        type(case_t), intent(inout) :: cases(:)
        integer, intent(inout) :: n
        character(*), parameter :: KEYS(*) = [character(len=24) :: 'NAME', 'FILE', 'LABELS', 'EXTRAFILES', 'EXTRA_ARGS', &
            'GFORTRAN_ARGS', 'INCLUDE_PATH', 'COPY_TO_BIN', 'NUM_IMAGES', 'SHARED_LIBRARY_FILES', 'STATIC_LIBRARY_FILES', 'FAIL', &
            'NO_FAST', 'NO_FAST_MATH', 'NO_DETECT_LEAKS', 'NO_STD_F23', 'NO_LLVM_GOC', 'HOST_STATIC_LIBRARY', &
            'SEPARATE_STATIC_LIBRARY', 'ISOLATE_MODULES']
        type(string_list_t) :: lines, words, extra
        character(len=:), allocatable :: text, call_text, line, key, file, value
        logical :: is_by_gfortran, is_by_lfortran
        integer :: i, k
        call read_file(folder // '/CMakeLists.txt', text)
        lines = split(text, LINE_END)
        i = 1
        do while (i <= lines%n)
            line = without_comment(lines%items(i)%s)
            i = i + 1
            if (.not. starts_with(adjustl(line), 'RUN(NAME')) cycle
            call_text = adjustl(line)
            do while (index(call_text, ')') == 0 .and. i <= lines%n)
                call_text = call_text // ' ' // without_comment(lines%items(i)%s)
                i = i + 1
            end do
            call words_of(call_text(5:index(call_text, ')') - 1), words)
            n = n + 1
            associate (this => cases(n))
                this%folder = folder
                key = ''
                file = ''
                extra = string_list_t()
                is_by_gfortran = .false.
                is_by_lfortran = .false.
                do k = 1, words%n
                    value = words%items(k)%s
                    if (any(KEYS == value)) then
                        key = value
                        if (key == 'FAIL') this%may_fail = .true.
                        cycle
                    end if
                    select case (key)
                    case ('NAME')
                        this%name = value
                    case ('FILE')
                        file = value
                    case ('LABELS')
                        if (value == 'gfortran') is_by_gfortran = .true.
                        if (starts_with(value, 'llvm')) is_by_lfortran = .true.
                    case ('EXTRAFILES', 'STATIC_LIBRARY_FILES', 'SHARED_LIBRARY_FILES')
                        call extra%push(value)
                    case ('GFORTRAN_ARGS')
                        call this%options%push(value)
                    case ('EXTRA_ARGS')
                        if (value == '--cpp') call this%options%push('-cpp')
                        if (value == '--fixed-form') call this%options%push('-ffixed-form')
                        if (value == '--openmp') call this%options%push('-fopenmp')
                        if (value == '--implicit-typing') continue
                    case ('INCLUDE_PATH')
                        call this%options%push('-I' // value)
                    end select
                end do
                if (len(file) == 0) file = this%name
                this%is_judged_by_itself = .not. is_by_gfortran
                do k = 1, extra%n
                    call this%files%push(extra%items(k)%s)
                end do
                if (.not. is_fortran(file)) then
                    do k = 1, 5
                        value = trim(ENDINGS(k))
                        if (file_exists(folder // '/' // file // value)) exit
                    end do
                    file = file // value
                end if
                call this%files%push(file)
                call this%options%push('-fcoarray=single')
                if (.not. (is_by_gfortran .or. is_by_lfortran)) n = n - 1
            end associate
        end do
    end subroutine read_lfortran

    pure function without_comment(line) result(part)
        character(*), intent(in) :: line
        character(len=:), allocatable :: part
        part = line(:index(line // '#', '#') - 1)
    end function without_comment

    pure logical function is_fortran(name)
        character(*), intent(in) :: name
        integer :: i
        is_fortran = .false.
        do i = 1, size(ENDINGS)
            if (ends_with(to_lower(name), trim(ENDINGS(i)))) is_fortran = .true.
        end do
    end function is_fortran

    subroutine words_of(text, words)
        !! The words between blanks.
        character(*), intent(in) :: text
        type(string_list_t), intent(out) :: words
        type(string_list_t) :: parts
        integer :: i
        parts = split(text, ' ')
        do i = 1, parts%n
            if (len_trim(parts%items(i)%s) > 0) call words%push(trim(parts%items(i)%s))
        end do
    end subroutine words_of

end module suite_cases
