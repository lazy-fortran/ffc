! The command ffc. It takes the options of gfortran, so CMake, fpm, make and configure can use it in its place.
!
!   ffc -c a.f90       checks the file with the modules it uses and writes a.o and the interfaces NAME.mod of its modules
!   ffc a.o b.f90 -lx  translates the whole program and links it with the libraries of C by cc
!
! An object file carries the source. FFC_HOME is the folder of the compiler and FFC_WORK one for passing files, both set by ffc.sh.
program ffc
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  use driver_files, only: text, append, has, read_file, write_file, file_exists, folder_of, base_of, ending_of, quoted, run, &
                          stop_with, next_line, number_text, lower
  use driver_words, only: word_set, add_word, add_words, has_word
  use driver_objects, only: object_with, sources_in
  use driver_sources, only: source_options, read_source, preprocess, is_fortran_name
  implicit none
  character(len=*), parameter :: end_of_line = new_line('a')
  character(len=*), parameter :: own_modules(*) = [character(len=16) :: 'iso_fortran_env', 'iso_c_binding', 'ieee_arithmetic', &
    'ieee_exceptions', 'ieee_features', 'omp_lib', 'omp_lib_kinds', 'openacc']

  type :: unit_record                                ! a file of the program
    character(len=:), allocatable :: name, facts, source
    logical :: is_wanted = .false.                   ! named itself, not only in an archive
    integer :: place = 0                             ! of its object file or archive in the command
    logical :: is_foreign = .false.                  ! from the folder of modules
    logical :: is_taken = .false.
    logical :: is_complete = .false., is_incomplete = .false.   ! known answers of all_there
  end type unit_record
  type(unit_record), allocatable :: units(:)
  integer, allocatable :: order(:)                   ! of the units in the program
  integer :: taken
  type(word_set) :: taken_words, taken_procedures    ! of the files in the program

  type(text), allocatable :: arguments(:), inputs(:), folders(:), library_folders(:), for_linker(:)
  type(text), allocatable :: used_folders(:)        ! where the modules of this file were found
  type(text), allocatable :: noted_folders(:)       ! where the modules of the modules were found, for commands without their -I
  type(source_options) :: options
  character(len=:), allocatable :: home, output, module_folder, compiler, modules, linker
  logical :: only_compile, only_preprocess, only_check, is_shared
  logical :: has_warnings = .false., are_errors = .false.
  integer :: place_now = 0                           ! of the file in the command whose units are read
  character(len=:), allocatable :: unchecked         ! the last file, until its mistakes would have been found
  character(len=:), allocatable :: files_of_c        ! quoted, that perhaps call the program
  character(len=:), allocatable :: data_of_c         ! names of variables that they define, each with a comma
  character(len=:), allocatable :: missing_in_c      ! names that they do not have, in lines, without the _ at the end
  character(len=:), allocatable :: symbols_of_c      ! lines FILE: ... NAME of the archives, not there: not read yet
  logical :: are_foreign = .false.                   ! units read now come from the folder of modules
  integer :: i

  call read_environment('FFC_HOME', home)
  call read_environment('FFC_WORK', options%work)
  if (home == '' .or. options%work == '') call stop_with('to be started by the command ffc, which sets FFC_HOME and FFC_WORK')
  call read_environment('FFC_MODULES', modules)      ! libraries of others compiled by ffc: NAME.mod and library.a
  if (modules == '') modules = home//'/modules'
  call read_environment('FFC_LINKER', linker)        ! the C or C++ compiler in whose place the command stands
  call read_environment('FFC_TOOLS', compiler)       ! host- for the programs built by gfortran
  allocate (used_folders(0), noted_folders(0))
  allocate (arguments(0), inputs(0), folders(0), library_folders(0), for_linker(0), options%defines(0), options%includes(0))
  allocate (units(0))
  output = ''
  module_folder = ''
  only_compile = .false.
  only_preprocess = .false.
  only_check = .false.
  is_shared = .false.
  call read_arguments()
  if (linker /= '') then
    call read_link_options()
    call link()
    stop
  end if
  linker = 'cc'
  call read_options()
  if (size(inputs) == 0) call stop_with('no input files')
  if (only_preprocess) then
    call show_preprocessed()
  else if (only_compile .or. only_check) then
    if (output /= '' .and. size(inputs) > 1) call stop_with('-o names one file, but there are more')
    do i = 1, size(inputs)
      call compile(inputs(i)%s)
    end do
  else
    call link()
  end if

contains

  subroutine read_environment(name, value)
    character(len=*), intent(in) :: name
    character(len=:), allocatable, intent(out) :: value
    integer :: length
    call get_environment_variable(name, length=length)
    allocate (character(len=length) :: value)
    if (length > 0) call get_environment_variable(name, value)
  end subroutine read_environment

  ! ------ Options

  subroutine read_arguments()                        ! @file stands for the arguments in it
    character(len=:), allocatable :: a, content
    integer :: i, length
    logical :: is_there
    do i = 1, command_argument_count()
      call get_command_argument(i, length=length)
      if (allocated(a)) deallocate (a)
      allocate (character(len=length) :: a)
      if (length > 0) call get_command_argument(i, a)
      if (length > 1 .and. a(1:min(1, length)) == '@') then
        call read_file(a(2:), content, is_there)
        if (is_there) then
          call divide(content)
          cycle
        end if
      end if
      call append(arguments, a)
    end do
  end subroutine read_arguments

  subroutine divide(content)                         ! at spaces, with quotes and backslashes as in the shell
    character(len=*), intent(in) :: content
    character(len=:), allocatable :: word
    character(len=1) :: c, mark
    integer :: i
    logical :: is_word
    word = ''
    mark = ' '
    is_word = .false.
    i = 1
    do while (i <= len(content))
      c = content(i:i)
      if (mark /= ' ' .and. c == mark) then
        mark = ' '
      else if (c == '\' .and. mark /= '''' .and. i < len(content)) then
        i = i + 1
        word = word//content(i:i)
        is_word = .true.
      else if (mark == ' ' .and. (c == '''' .or. c == '"')) then
        mark = c
        is_word = .true.
      else if (mark == ' ' .and. (c == ' ' .or. iachar(c) < 32)) then
        if (is_word) call append(arguments, word)
        word = ''
        is_word = .false.
      else
        word = word//c
        is_word = .true.
      end if
      i = i + 1
    end do
    if (is_word) call append(arguments, word)
  end subroutine divide

  subroutine read_link_options()                     ! of the C or C++ compiler, which gets what is not meant for ffc
    character(len=:), allocatable :: a
    integer :: i
    i = 0
    do while (i < size(arguments))
      i = i + 1
      a = arguments(i)%s
      if (a == '-shared') is_shared = .true.
      if (index(a, '-L') == 1 .and. len(a) > 2) call append(library_folders, a(3:))
      if (a == '-o' .and. i < size(arguments)) then
        i = i + 1
        output = arguments(i)%s
      else if (a /= '') then
        call append(for_linker, a)
      end if
    end do
  end subroutine read_link_options

  subroutine read_options()
    character(len=:), allocatable :: a, value, language
    integer :: i, status
    language = ''
    i = 0
    do while (i < size(arguments))
      i = i + 1
      a = arguments(i)%s
      if (len(a) < 2 .or. a(1:min(1, len(a))) /= '-') then
        if (a /= '') call append(inputs, a)
        if (a /= '') call append(for_linker, a)
        cycle
      end if
      if (is_undone(i)) cycle
      select case (a)
      case ('--version')
        write (output_unit, '(a)') 'GNU Fortran (ffc, a compiler with the options of gfortran) 16.1.0'
        stop
      case ('-dumpversion', '-dumpfullversion')
        write (output_unit, '(a)') '16.1.0'
        stop
      case ('-dumpmachine')
        write (output_unit, '(a)') 'x86_64-pc-linux-gnu'
        stop
      case ('-v', '-###')
        write (error_unit, '(a)') 'ffc version 16.1.0'
        if (size(arguments) == 1) stop
      case ('-c', '-S')
        only_compile = .true.
      case ('-E')
        only_preprocess = .true.
      case ('-fsyntax-only')
        only_check = .true.
      case ('-Wall', '-Wextra', '-Wuninitialized', '-Wmaybe-uninitialized')
        has_warnings = .true.
      case ('-Werror')
        are_errors = .true.
      case ('-w')
        has_warnings = .false.
      case ('-cpp')
        options%is_preprocessed = .true.
      case ('-nocpp')
        options%is_not_preprocessed = .true.
      case ('-ffree-form')
        options%is_free = .true.
        options%is_fixed = .false.
      case ('-ffixed-form')
        options%is_fixed = .true.
        options%is_free = .false.
      case ('-ffixed-line-length-none', '-ffixed-line-length-0')
        options%width = 0
      case ('-fd-lines-as-comments')
        if (options%debug_lines == 0) options%debug_lines = 1
      case ('-fd-lines-as-code')
        options%debug_lines = 2
      case ('-fbackslash')
        options%has_escapes = .true.
      case ('-std=f95', '-std=f2003', '-std=f2008', '-std=f2018', '-std=f2023')
        options%language = a(7:)
        if (a == '-std=f95') options%language = '1995'
      case ('-std=lfortran')
        options%language = 'lfortran'
      case ('-std=gnu', '-std=legacy')
        options%language = 'gnu'
        if (a == '-std=legacy') options%has_old_formats = .true.
      case ('-fdec', '-fdec-format-defaults', '-fdec-blank-format-item')
        options%has_old_formats = .true.
        if (a == '-fdec' .and. options%debug_lines == 0) options%debug_lines = 1
      case ('-fopenmp')
        options%has_openmp = .true.                  ! directives become threads
        call append(for_linker, a)                   ! for C
      case ('-fdefault-integer-8')
        call add_kinds('integers(8)')
      case ('-fdefault-real-8')
        call add_kinds('reals(8)')
        if (.not. has(arguments, '-fdefault-double-8')) call add_kinds('doubles(16)')
      case ('-fdefault-real-10', '-fdefault-real-16')
        call add_kinds('reals('//a(16:)//')')
        if (.not. has(arguments, '-fdefault-double-8')) call add_kinds('doubles(16)')
      case ('-fdefault-double-8')
      case ('-freal-4-real-8', '-freal-4-real-10', '-freal-4-real-16', '-freal-8-real-4', '-freal-8-real-10', '-freal-8-real-16')
        call add_kinds('kind'//a(8:8)//'('//a(15:)//')')
      case ('-fno-range-check')
        call add_kinds('overflow(wrap)')
      case ('-fno-realloc-lhs')
        call add_kinds('shapes(kept)')
      case ('-fno-automatic')
        call add_kinds('locals(saved)')
      case ('-fno-align-commons')
        call add_kinds('commons(packed)')
      case ('-fno-sign-zero')
        call add_kinds('zeros(unsigned)')
      case ('-finit-local-zero')
        call add_kinds('unset_integers(0) unset_reals(zero) unset_logicals(false) unset_texts(0)')
      case ('-finit-derived')
        call add_kinds('unset_types(filled)')
      case ('-fbounds-check')
        call add_checks('bounds')
      case ('-finteger-4-integer-8')
        call stop_with('the option '//a//' would change the kinds of numbers, which ffc cannot do')
      case ('-shared')
        is_shared = .true.
        call append(for_linker, a)
      case ('-static', '-static-libgcc', '-static-libstdc++', '-pthread', '-rdynamic', '-pie', '-no-pie', '-s', '-nostdlib', &
            '-nodefaultlibs', '-nostartfiles', '-fopenacc')
        call append(for_linker, a)
      case ('-static-libgfortran', '-lgfortran', '-lquadmath', '-lcaf_single', '-static-libquadmath')
      case ('-Xlinker', '-T', '-u', '-z', '-framework')
        call append(for_linker, a)
        i = i + 1
        call append(for_linker, arguments(i)%s)
      case ('-MF', '-MT', '-MQ', '-idirafter', '-Xpreprocessor', '-Xassembler', '-arch', '-iquote')
        i = i + 1
      case ('-imultilib', '-MD', '-MMD', '-MP', '-M', '-MM', '-pipe', '-p', '-pg', '--coverage', '-ansi', '-pedantic')
      case default
        select case (a(1:2))
        case ('-o', '-I', '-J', '-D', '-U', '-L', '-l', '-x', '-B')
          if (len(a) > 2) then
            value = a(3:)
          else
            i = i + 1
            if (i > size(arguments)) call stop_with('nothing behind '//a)
            value = arguments(i)%s
          end if
          select case (a(1:2))
          case ('-o')
            output = value
          case ('-I')
            call append(folders, value)
          case ('-J')
            module_folder = value
          case ('-D', '-U')
            call append(options%defines, a(1:2)//value)
          case ('-L')
            call append(library_folders, value)
            call append(for_linker, '-L'//value)
          case ('-l')
            call append(for_linker, '-l'//value)
          case ('-x')
            if (index(value, 'cpp-input') > 0) options%is_preprocessed = .true.
          end select
        case default
          if (index(a, '-fcheck=') == 1) then
            call add_checks(a(9:))
          else if (index(a, '-finit-integer=') == 1) then
            call add_kinds('unset_integers('//a(16:)//')')
          else if (index(a, '-finit-character=') == 1) then
            call add_kinds('unset_texts('//a(18:)//')')
          else if (index(a, '-finit-logical=') == 1) then
            call add_kinds('unset_logicals('//lower(a(16:))//')')
          else if (index(a, '-finit-real=') == 1) then
            call add_kinds('unset_reals('//lower(a(13:))//')')
          else if (index(a, '-Wl,') == 1) then
            call append(for_linker, a)
          else if (index(a, '-ffixed-line-length-') == 1) then
            read (a(21:), *, iostat=status) options%width
            if (status /= 0) call stop_with('a number is expected in '//a)
          else if (a == '-isystem' .or. a == '-include') then
            i = i + 1
            if (a == '-isystem' .and. i <= size(arguments)) call append(folders, arguments(i)%s)
          else if (index(a, '-print-') == 1) then
            call run('cc '//quoted(a), status)
            stop
          end if                                     ! others change the speed of the program, or warnings
        end select
      end select
    end do
    if (module_folder /= '') call append(options%includes, module_folder)
    do i = 1, size(folders)
      call append(options%includes, folders(i)%s)
    end do
  end subroutine read_options

  function is_undone(place) result(answer)           ! by the opposite later in the command: -fX and -fno-X
    integer, intent(in) :: place
    logical :: answer
    character(len=:), allocatable :: opposite
    integer :: i
    answer = .false.
    if (index(arguments(place)%s, '-f') /= 1) return
    opposite = '-fno-'//arguments(place)%s(3:)
    if (index(arguments(place)%s, '-fno-') == 1) opposite = '-f'//arguments(place)%s(6:)
    do i = place + 1, size(arguments)
      if (arguments(i)%s == opposite) answer = .true.
    end do
  end function is_undone

  subroutine add_kinds(kinds)
    character(len=*), intent(in) :: kinds
    if (.not. allocated(options%kinds)) options%kinds = ''
    options%kinds = options%kinds//' '//kinds
  end subroutine add_kinds

  ! bounds,do or all. The program looks for memory that it does not get in any case. bits and array-temps are ignored
  subroutine add_checks(list)
    character(len=*), intent(in) :: list
    character(len=9), parameter :: names(4) = [character(len=9) :: 'bounds', 'do', 'pointer', 'recursion']
    integer :: i
    do i = 1, size(names)
      if (index(','//list//',', ',no-'//trim(names(i))//',') > 0) cycle
      if (names(i) == 'recursion' .and. (has(arguments, '-fopenmp') .or. has(arguments, '-frecursive'))) cycle
      if (index(','//list//',', ',all,') > 0 .or. index(','//list//',', ','//trim(names(i))//',') > 0) &
        call add_kinds('checks('//trim(names(i))//')')
    end do
  end subroutine add_checks

  subroutine show_preprocessed()
    character(len=:), allocatable :: content
    integer :: i
    do i = 1, size(inputs)
      call preprocess(inputs(i)%s, options, content)
      if (output /= '' .and. output /= '-') then
        call write_file(output, content)
      else
        call write_file('/dev/stdout', content)
      end if
    end do
  end subroutine show_preprocessed

  ! ------ One file

  function tool(name) result(command)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: command
    command = quoted(home//'/'//compiler//name)
  end function tool

  subroutine describe(source, facts, interfaces)     ! facts: a line for each unit and use statement
    character(len=*), intent(in) :: source
    character(len=:), allocatable, intent(out) :: facts, interfaces
    character(len=:), allocatable :: content
    integer :: status, at
    logical :: is_there
    call write_file(options%work//'/source', source)
    call run(tool('describe_file')//' < '//quoted(options%work//'/source')//' > '//quoted(options%work//'/facts')// &
             ' 2> '//quoted(options%work//'/message'), status)
    if (status /= 0) call stop_with_mistakes(source)
    call read_file(options%work//'/facts', content, is_there)
    at = index(end_of_line//content, end_of_line//'interface ')
    if (at == 0) at = len(content) + 1
    facts = content(:at - 1)
    interfaces = content(at:)
  end subroutine describe

  subroutine compile(name)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: source, facts, object
    if (.not. is_fortran_name(name)) then
      call compile_with_c(name, output)
      return
    end if
    call translate(name, source, facts, .false.)
    if (only_check) return
    object = output
    if (object == '') object = without_ending(base_of(name))//'.o'
    call write_file(object, object_with(record(name, facts, source)))
  end subroutine compile

  function has_statements(source) result(answer)     ! not only comments
    character(len=*), intent(in) :: source
    logical :: answer
    character(len=:), allocatable :: line
    logical :: is_fixed
    integer :: at, first, last
    answer = .true.
    at = 1
    call next_line(source, at, first, last)
    is_fixed = index(source(first:last), 'form(fixed)') > 0
    do while (at > 0)
      call next_line(source, at, first, last)
      line = trim(adjustl(source(first:last)))//' '
      if (line == ' ' .or. line(1:1) == '!' .or. line(1:1) == '#') cycle
      if (is_fixed .and. scan(source(first:first), 'cC*') > 0) cycle
      return
    end do
    answer = .false.
  end function has_statements

  function record(name, facts, source) result(r)
    character(len=*), intent(in) :: name, facts, source
    character(len=:), allocatable :: r
    r = number_text(len(facts))//' '//number_text(len(source))//' '//name//end_of_line//facts//source
  end function record

  function without_ending(name) result(s)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: s
    integer :: at
    at = index(name, '.', back=.true.)
    if (at < 2) at = len(name) + 1
    s = name(:at - 1)
  end function without_ending

  subroutine compile_with_c(name, object)            ! object can be empty
    character(len=*), intent(in) :: name, object
    character(len=:), allocatable :: command
    integer :: i, status
    command = 'cc -c'
    do i = 1, size(arguments)
      if (index(arguments(i)%s, '-I') == 1 .or. index(arguments(i)%s, '-D') == 1 .or. index(arguments(i)%s, '-O') == 1 .or. &
          arguments(i)%s == '-fPIC' .or. arguments(i)%s == '-fopenmp') command = command//' '//quoted(arguments(i)%s)
    end do
    if (object /= '') command = command//' -o '//quoted(object)
    call run(command//' '//quoted(name), status)
    if (status /= 0) stop 1, quiet=.true.
  end subroutine compile_with_c

  ! Checks a file and writes the interfaces of its modules. With is_whole the link checks it, because it is the only file
  subroutine translate(name, source, facts, is_whole)
    character(len=*), intent(in) :: name
    logical, intent(in) :: is_whole
    character(len=:), allocatable, intent(out) :: source, facts
    character(len=:), allocatable :: interfaces, used
    type(text), allocatable :: known(:)
    if (.not. file_exists(name)) call stop_with(name//': no such file')
    call read_source(name, options, source)
    facts = ''
    if (.not. has_statements(source)) return         ! some generators write such files
    call describe(source, facts, interfaces)
    allocate (known(0))
    used = ''
    call add_used(name, facts, facts, known, used)
    unchecked = used//source
    if (.not. is_whole) call check_file()
    call write_interfaces(facts, interfaces, source)
  end subroutine translate

  subroutine check_file()                            ! unchecked: with the interfaces of the modules that it uses
    integer :: status
    if (.not. allocated(unchecked)) return
    call write_file(options%work//'/checked_file', unchecked)
    call run('cat '//quoted(options%work//'/checked_file')//' '//quoted(home//'/library.x86_64')//' | '//tool('fortran_to_a2')// &
             ' > '//quoted(options%work//'/checked')//' 2> '//quoted(options%work//'/message'), status)
    if (status /= 0) call stop_with_mistakes(unchecked)
    deallocate (unchecked)
  end subroutine check_file

  ! The compiler ends at the first mistake and says little about it. fortcheck shows all of them, so it takes over where it is there
  ! and agrees that something is wrong. content: all that the compiler has read, or empty
  subroutine stop_with_mistakes(content)
    character(len=*), intent(in) :: content
    character(len=:), allocatable :: found, message, name, own
    integer :: ignored_status                        ! mistakes were found
    integer :: line
    logical :: is_there
    found = ''
    message = options%work//'/message'
    if (content /= '') then
      name = options%work//'/mistakes'
      call write_file(name//'.f90', content)
      call run(checker(name//'.f90')//" 2> /dev/null | sed -n '/: error: /{N;N;p;}' > "//quoted(name), ignored_status)
      call read_file(name, found, is_there)
      if (.not. is_there) found = ''
    end if
    call run("sed -e '/^STOP 1$/d' -e 's/^\([^:]*:[0-9]*:[0-9]*: \)/\1error: /' "// &
             "-e 's/^x_[a-z_0-9]*$/ffc: error: the runtime library has no &/' "//quoted(message)//' > '//quoted(message//'s'), &
             ignored_status)                         ! in the same form, without the line of stop
    call read_file(message//'s', own, is_there)
    if (.not. is_there) own = ''
    line = index(own, ':')
    line = line + index(own(line + 1:), ':')         ! file and line
    if (index(found, own(:line)) == 0) found = own//found      ! fortcheck did not see it, so it can be all that is wrong
    write (error_unit, '(a)', advance='no') found
    stop 1, quiet=.true.
  end subroutine stop_with_mistakes

  function checker(name) result(command)             ! fortcheck of ffc or another one, for this file
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: command
    command = '{ p='//quoted(home//'/fortcheck')//'; [ -x "$p" ] || p=$(command -v fortcheck) && "$p" '//quoted(name)//'; }'
  end function checker

  ! The interfaces of all modules that a file uses, those that others need first
  recursive subroutine add_used(name, facts, own, known, used)
    character(len=*), intent(in) :: name, facts, own ! own: facts of the file itself, whose modules are not read
    type(text), allocatable, intent(inout) :: known(:)
    character(len=:), allocatable, intent(inout) :: used
    character(len=:), allocatable :: line, unit
    integer :: at, first, last, space
    at = 1
    if (len(facts) == 0) return
    do while (at > 0)
      call next_line(facts, at, first, last)
      line = facts(first:last)
      if (index(line, 'use ') == 1) call add_module(name, line(5:), '.mod', own, known, used)
      if (index(line, 'folder ') == 1) call note(noted_folders, line(8:))
      if (index(line, 'submodule ') == 1) then
        unit = line(11:)
        space = index(unit, ' ')
        line = unit(space + 1:)
        line = line(:index(line, ' ') - 1)           ! the parent
        if (index(end_of_line//own, end_of_line//'module '//unit(:space - 1)//end_of_line) > 0) cycle
        if (line == unit(:space - 1)) then
          call add_module(name, line, '.smod', '', known, used)
        else
          call add_module(name, unit(:space - 1)//'@'//line, '.smod', '', known, used)
        end if
      end if
    end do
  end subroutine add_used

  recursive subroutine add_module(name, module_name, ending, own, known, used)
    character(len=*), intent(in) :: name, module_name, ending, own
    type(text), allocatable, intent(inout) :: known(:)
    character(len=:), allocatable, intent(inout) :: used
    character(len=:), allocatable :: content, path
    integer :: i, bytes, start
    logical :: is_there
    if (has(known, module_name)) return
    if (index(end_of_line//own, end_of_line//'module '//module_name//end_of_line) > 0) return
    is_there = .false.
    path = module_name//ending
    if (allocated(options%includes)) then
      do i = 1, size(options%includes)
        path = options%includes(i)%s//'/'//module_name//ending
        call read_file(path, content, is_there)
        if (is_there) exit
      end do
    end if
    if (.not. is_there) then
      path = module_name//ending
      call read_file(path, content, is_there)
    end if
    if (.not. is_there) then
      do i = 1, size(noted_folders)
        path = noted_folders(i)%s//module_name//ending
        call read_file(path, content, is_there)
        if (is_there) exit
      end do
      if (.not. is_there) path = module_name//ending
    end if
    if (is_there) call note(used_folders, full_path(folder_of(path)))
    if (is_there) is_there = index(content, 'ffc ') == 1
    if (.not. is_there) then                         ! of a library that ffc has compiled beside the one of another compiler
      if (allocated(content)) deallocate (content)
      call read_file(modules//'/'//module_name//ending, content, is_there)
      if (is_there) path = modules//'/'//module_name//ending
    end if
    if (.not. is_there) then
      if (any(own_modules == module_name)) return
      if (file_exists(path)) call stop_with(path//' was not written by ffc and '//modules//' has no other one')
      call stop_with(name//': cannot open the module file '//module_name//ending//' of the module '//module_name)
    end if
    read (content(5:), *) bytes                      ! ffc BYTES, then the facts, then the text
    start = index(content, end_of_line) + 1
    call note_modules(content(start:start + bytes - 1), known)
    call add_used(path, content(start:start + bytes - 1), content(start:start + bytes - 1), known, used)
    used = used//content(start + bytes:)
  end subroutine add_module

  subroutine note(list, s)
    type(text), allocatable, intent(inout) :: list(:)
    character(len=*), intent(in) :: s
    if (.not. has(list, s)) call append(list, s)
  end subroutine note

  function full_path(folder) result(path)
    character(len=*), intent(in) :: folder
    character(len=:), allocatable :: path
    if (index(folder, '/') == 1) then
      path = folder
    else
      call read_environment('PWD', path)
      path = path//'/'//folder
    end if
  end function full_path

  function folder_lines() result(lines)
    character(len=:), allocatable :: lines
    integer :: i
    lines = ''
    do i = 1, size(used_folders)
      lines = lines//'folder '//used_folders(i)%s//end_of_line
    end do
  end function folder_lines

  subroutine note_modules(facts, known)              ! that a file has
    character(len=*), intent(in) :: facts
    type(text), allocatable, intent(inout) :: known(:)
    integer :: at, first, last
    at = 1
    if (len(facts) == 0) return
    do while (at > 0)
      call next_line(facts, at, first, last)
      if (index(facts(first:last), 'module ') == 1) call append(known, facts(first + 7:last))
    end do
  end subroutine note_modules

  subroutine write_interfaces(facts, interfaces, source)
    character(len=*), intent(in) :: facts, interfaces, source
    character(len=:), allocatable :: line, name, header, own_facts, all_facts, folder, ancestor
    integer :: at, first, last, start, next, ending, space
    folder = ''
    all_facts = folder_lines()//facts
    if (module_folder /= '') folder = module_folder//'/'
    at = 1
    call next_line(source, at, first, last)
    header = '!$fo language(gnu) links(c)'
    if (options%has_openmp) header = header//' directives(openmp)'
    header = header//end_of_line
    start = 1
    do while (start <= len(interfaces))              ! interface NAME, then its text
      at = start
      call next_line(interfaces, at, first, last)
      name = interfaces(first + 10:last)
      next = index(interfaces(last + 1:), end_of_line//'end module '//name//end_of_line)
      if (next == 0) call stop_with('the interface of '//name//' has no end')
      ending = last + next + len('end module ') + len(name) + 1
      own_facts = 'module '//name//end_of_line
      own_facts = folder_lines()//own_facts
      call add_uses(interfaces(last + 2:ending), own_facts)
      call replace_file(folder//name//'.mod', 'ffc '//number_text(len(own_facts))//end_of_line//own_facts//header// &
                        interfaces(last + 2:ending))
      call replace_file(folder//name//'.smod', 'ffc '//number_text(len(all_facts))//end_of_line//all_facts//source)
      start = ending + 1
    end do
    at = 1
    do while (at > 0 .and. len(facts) > 0)
      call next_line(facts, at, first, last)
      line = facts(first:last)
      if (index(line, 'submodule ') /= 1) cycle
      line = line(11:)
      space = index(line, ' ')
      ancestor = line(:space - 1)
      name = line(index(line, ' ', back=.true.) + 1:)
      call replace_file(folder//ancestor//'@'//name//'.smod', 'ffc '//number_text(len(all_facts))//end_of_line//all_facts//source)
    end do
  end subroutine write_interfaces

  subroutine add_uses(interface_text, facts)
    character(len=*), intent(in) :: interface_text
    character(len=:), allocatable, intent(inout) :: facts
    character(len=:), allocatable :: line
    integer :: at, first, last
    at = 1
    do while (at > 0)
      call next_line(interface_text, at, first, last)
      line = interface_text(first:last)
      if (index(line, 'use ') /= 1 .and. index(line, 'use,') /= 1 .and. index(line, 'use::') /= 1) cycle
      if (index(line, 'intrinsic ::') > 0 .and. index(line, 'non_intrinsic') == 0) cycle
      if (index(line, '::') > 0 .and. (line(4:4) == ',' .or. line(4:4) == ':' .or. line(5:5) == ':')) then
        line = adjustl(line(index(line, '::') + 2:))
      else
        line = adjustl(line(5:))
      end if
      last = scan(line, ', ;')
      if (last == 0) last = len(line) + 1
      if (index(facts, end_of_line//'use '//line(:last - 1)//end_of_line) == 0) &
        facts = facts//'use '//line(:last - 1)//end_of_line
    end do
  end subroutine add_uses

  subroutine replace_file(name, content)             ! an equal file keeps its time, so that its users are not compiled again
    character(len=*), intent(in) :: name, content
    character(len=:), allocatable :: before
    logical :: is_there
    call read_file(name, before, is_there)
    if (is_there) then
      if (len(before) == len(content)) then
        if (before == content) return
      end if
    end if
    call write_file(name, content)
  end subroutine replace_file

  ! ------ The program

  function is_source_of_c(name) result(answer)
    character(len=*), intent(in) :: name
    logical :: answer
    select case (ending_of(name))
    case ('c', 'cc', 'cpp', 'cxx', 'C', 's', 'S')
      answer = .true.
    case default
      answer = .false.
    end select
  end function is_source_of_c

  subroutine link()
    character(len=:), allocatable :: source, facts, rest, command, program_text, name, program_facts, file, object
    type(text), allocatable :: found(:)
    logical :: is_archive, has_others
    integer :: i, status
    program_text = options%work//'/program'
    rest = ''
    files_of_c = ''
    do i = 1, size(for_linker)
      name = for_linker(i)%s
      place_now = i
      if (name(1:1) /= '-') then
        if (is_fortran_name(name)) then
          call translate(name, source, facts, count_of_sources() == 1)
          call add_unit(name, facts, source, .true.)
          cycle
        end if
        if (is_source_of_c(name)) then               ! its names are needed before the program is translated
          object = options%work//'/'//without_ending(base_of(name))//number_text(i)//'.o'
          call compile_with_c(name, object)
          name = object
        end if
        call sources_in(name, found, is_archive, has_others)
        call add_units(found, .not. is_archive)
        if (size(found) > 0 .and. .not. is_archive .and. ending_of(name) == 'o') cycle
        if (has_others) files_of_c = files_of_c//' '//quoted(name)
      else if (index(name, '-l') == 1) then
        call find_library(name(3:), found, file, has_others)
        call add_units(found, .false.)
        if (file /= '' .and. has_others) files_of_c = files_of_c//' '//quoted(file)
      end if
      rest = rest//' '//quoted(name)
    end do
    if (output == '') output = 'a.out'
    if (size(units) > 0 .and. file_exists(modules//'/library.a')) then
      are_foreign = .true.
      call sources_in(modules//'/library.a', found, is_archive, has_others)
      call add_units(found, .false.)
      rest = ' -Wl,--copy-dt-needed-entries'//rest   ! the C libraries below the Fortran library of another compiler
    end if
    if (size(units) == 0) then
      call run(linker//' -o '//quoted(output)//rest//' -lm', status)
      if (status /= 0) stop 1, quiet=.true.
      return
    end if
    call write_program(program_text, program_facts)
    name = exported_names()
    if (name /= '') name = ' exports('//name//')'
    if (data_of_c /= '') name = name//' data('//data_of_c(:len(data_of_c) - 1)//')'
    call write_file(options%work//'/first_line', '!$fo language(gnu) links(c)'//name//end_of_line)
    if (has_warnings) call warn(program_text//'.f90')
    command = '{ cat '//quoted(options%work//'/first_line')//' '//quoted(program_text)//' '// &
              quoted(home//'/library.x86_64')//' | '//tool('fortran_to_a2')//' > '// &
              quoted(options%work//'/a2')//' && cat '// &
              quoted(home//'/program_start_c.a2')//' '// &
              quoted(home//'/system_call_x86_64.a2')//' '//quoted(home//'/float_state_x86_64.a2')//' '// &
              quoted(options%work//'/a2')//' | '//quoted(home//'/starter')//' '//quoted(home//'/a2')//' > '// &
              quoted(options%work//'/image')//' && '// &
              tool('object_file')//' < '//quoted(options%work//'/image')//' > '//quoted(options%work//'/program.o')// &
              '; } 2> '//quoted(options%work//'/message')
    call run(command, status)
    if (status /= 0) then
      call check_file()                              ! names the line in its own file
      call stop_with_mistakes('')
    end if
    if (is_shared) then                              ! a library keeps its source for the programs that use it
      call write_file(options%work//'/source.o', object_with(all_records()))
      rest = ' '//quoted(options%work//'/source.o')//rest
    end if
    call run(linker//' -o '//quoted(output)//' '//quoted(options%work//'/program.o')//rest//' -lm', status)
    if (status /= 0) stop 1, quiet=.true.
  end subroutine link

  function count_of_sources() result(count)          ! in Fortran, which this call of the command translates
    integer :: count, i
    count = 0
    do i = 1, size(for_linker)
      if (for_linker(i)%s(1:1) == '-') cycle
      if (is_fortran_name(for_linker(i)%s)) count = count + 1
    end do
  end function count_of_sources

  ! Mistakes that show in the whole program only, such as a value that another procedure has to give first
  subroutine warn(own_text)
    character(len=*), intent(in) :: own_text         ! the program without libraries that are compiled beside it
    character(len=:), allocatable :: found
    integer :: ignored_status                        ! mistakes were found
    logical :: is_there
    call run(checker(own_text)// &
             " 2> /dev/null | sed -n '/: error: /{s//: warning: /;N;N;p;}' > "//quoted(options%work//'/warnings'), ignored_status)
    call read_file(options%work//'/warnings', found, is_there)
    if (.not. is_there) return
    if (len(found) == 0) return
    write (error_unit, '(a)', advance='no') found
    if (are_errors) call stop_with('warnings are errors because of -Werror')
  end subroutine warn

  function all_records() result(r)
    character(len=:), allocatable :: r
    integer :: i
    r = ''
    do i = 1, size(units)
      if (units(i)%is_taken) r = r//record(units(i)%name, units(i)%facts, units(i)%source)
    end do
  end function all_records

  subroutine find_library(name, found, file, has_others)         ! the first one in the folders of -L, otherwise file is empty
    character(len=*), intent(in) :: name
    type(text), allocatable, intent(out) :: found(:)
    character(len=:), allocatable, intent(out) :: file
    logical, intent(out) :: has_others
    logical :: is_archive
    integer :: i
    allocate (found(0))
    has_others = .true.
    do i = 1, size(library_folders)
      file = library_folders(i)%s//'/lib'//name//'.so'
      if (.not. file_exists(file)) file = library_folders(i)%s//'/lib'//name//'.a'
      if (.not. file_exists(file)) cycle
      call sources_in(file, found, is_archive, has_others)
      return
    end do
    file = ''
  end subroutine find_library

  subroutine find_missing_names()
    integer :: status
    logical :: is_there
    missing_in_c = end_of_line
    data_of_c = ''
    if (files_of_c == '') return
    call run("for f in"//files_of_c//"; do case $f in *.so*) nm -D ""$f"";; *) nm ""$f"";; esac; done "// &
             "2> /dev/null > "//quoted(options%work//'/names')//"; sed -n 's/^ *U \([a-z0-9_]*\)_$/\1/p; "// &
             "s/^ *U \(__BLNK_\)_$/\1/p; s/^ *U CFI_.*/CFI_/p' "//quoted(options%work//'/names')//' | sort -u > '// &
             quoted(options%work//'/missing'), status)
    call read_file(options%work//'/missing', missing_in_c, is_there)
    if (.not. is_there) missing_in_c = ''
    missing_in_c = end_of_line//missing_in_c
    call run("sed -n 's/^[0-9a-f]* [BCDGRSV] \([A-Za-z0-9_]*\)$/\1/p' "//quoted(options%work//'/names')//' | sort -u | '// &
             "tr '\n' ',' > "//quoted(options%work//'/data'), status)
    call read_file(options%work//'/data', data_of_c, is_there)
    if (.not. is_there) data_of_c = ''
  end subroutine find_missing_names

  subroutine add_descriptors()                       ! the functions of ISO_Fortran_binding.h
    character(len=:), allocatable :: source, facts, interfaces
    call read_source(home//'/descriptors.f90', options, source)
    call describe(source, facts, interfaces)
    call add_unit(home//'/descriptors.f90', facts, source, .true.)
  end subroutine add_descriptors

  function exported_names() result(names)            ! that C uses, with _ at the end: perhaps of procedures and common blocks
    character(len=:), allocatable :: names
    integer :: i
    names = '*'
    if (is_shared) return
    names = missing_in_c
    do i = 1, len(names)
      if (names(i:i) == end_of_line) names(i:i) = ','
    end do
    if (len(names) > 0) names = names(2:len(names) - 1)
  end function exported_names

  subroutine add_units(found, is_wanted)
    type(text), intent(in) :: found(:)
    logical, intent(in) :: is_wanted
    integer :: i, at, start, fact_bytes, source_bytes, behind
    character(len=:), allocatable :: line
    do i = 1, size(found)
      at = 1
      do while (at + 4 < len(found(i)%s))
        if (iachar(found(i)%s(at:at)) == 0) then     ! between the parts that the linker has joined
          at = at + 1
          cycle
        end if
        start = at + index(found(i)%s(at:), end_of_line)
        line = found(i)%s(at:start - 2)
        read (line, *) fact_bytes, source_bytes
        behind = index(line, ' ')
        behind = behind + index(line(behind + 1:), ' ')
        call add_unit(line(behind + 1:), found(i)%s(start:start + fact_bytes - 1), &
                      found(i)%s(start + fact_bytes:start + fact_bytes + source_bytes - 1), is_wanted)
        at = start + fact_bytes + source_bytes
      end do
    end do
  end subroutine add_units

  subroutine add_unit(name, facts, source, is_wanted)
    character(len=*), intent(in) :: name, facts, source
    logical, intent(in) :: is_wanted
    type(unit_record), allocatable :: larger(:)
    integer :: i, n
    n = size(units)
    do i = 1, n                                      ! an archive can be named twice
      if (len(units(i)%source) /= len(source)) cycle
      if (units(i)%source /= source) cycle
      units(i)%is_wanted = units(i)%is_wanted .or. is_wanted
      return
    end do
    allocate (larger(n + 1))
    do i = 1, n
      call move_alloc(units(i)%name, larger(i)%name)
      call move_alloc(units(i)%facts, larger(i)%facts)
      call move_alloc(units(i)%source, larger(i)%source)
      larger(i)%is_wanted = units(i)%is_wanted
      larger(i)%is_foreign = units(i)%is_foreign
      larger(i)%place = units(i)%place
    end do
    larger(n + 1)%place = place_now
    larger(n + 1)%is_foreign = are_foreign
    larger(n + 1)%name = name
    larger(n + 1)%facts = facts
    larger(n + 1)%source = source
    larger(n + 1)%is_wanted = is_wanted
    call move_alloc(larger, units)
  end subroutine add_unit

  ! The files of the program, each behind the modules it uses. From archives come the modules in use with their submodules, and the
  ! files with procedures outside of modules or with names of C that are wanted
  subroutine write_program(name, facts)
    character(len=*), intent(in) :: name
    character(len=:), allocatable, intent(out) :: facts
    integer :: i, unit, own_unit
    logical :: has_more
    open (newunit=unit, file=name, access='stream', form='unformatted', status='replace', action='write')
    facts = ''
    call find_missing_names()
    if (index(missing_in_c, end_of_line//'CFI_'//end_of_line) > 0) call add_descriptors()
    allocate (order(size(units)))
    taken = 0
    do i = 1, size(units)
      if (units(i)%is_wanted) call take(i, unit, facts)
    end do
    if (.not. any(units%is_wanted) .or. is_shared) then
      do i = 1, size(units)
        if (.not. units(i)%is_foreign) call take(i, unit, facts)
      end do
    end if
    has_more = .true.
    do while (has_more)
      has_more = .false.
      do i = 1, size(units)
        if (units(i)%is_taken) cycle
        if (.not. completes(units(i)%facts, facts)) then
          if (.not. binds_wanted(units(i)%facts, facts) .and. .not. is_called(i)) cycle
          if (.not. all_there(i)) cycle
        end if
        call take(i, unit, facts)
        has_more = .true.
      end do
    end do
    close (unit)
    if (.not. has_warnings) return
    open (newunit=own_unit, file=name//'.f90', access='stream', form='unformatted', status='replace', action='write')
    do i = 1, taken
      if (.not. units(order(i))%is_foreign) write (own_unit) units(order(i))%source
    end do
    close (own_unit)
  end subroutine write_program

  function is_called(i) result(answer)               ! an external procedure whose name stands in the program, which has none yet
    integer, intent(in) :: i
    logical :: answer
    integer :: at, first, last
    answer = .false.
    if (index(end_of_line//units(i)%facts, end_of_line//'procedure ') == 0) return
    if (index(end_of_line//units(i)%facts, end_of_line//'program ') > 0) return
    at = 1
    do while (at > 0)
      call next_line(units(i)%facts, at, first, last)
      if (index(units(i)%facts(first:last), 'procedure ') /= 1) cycle
      if (has_word(taken_procedures, units(i)%facts(first + 10:last))) then
        answer = .false.
        return
      end if
      if (answer) cycle
      answer = index(missing_in_c, end_of_line//units(i)%facts(first + 10:last)//end_of_line) > 0
      if (answer) cycle
      answer = has_word(taken_words, units(i)%facts(first + 10:last))
      if (answer) answer = .not. comes_from_c(units(i)%facts(first + 10:last), units(i)%place)
    end do
  end function is_called

  function comes_from_c(name, place) result(answer)  ! an archive in front of this place in the command has the procedure
    character(len=*), intent(in) :: name
    integer, intent(in) :: place
    logical :: answer
    character(len=:), allocatable :: files
    integer :: i, status
    logical :: is_there
    answer = .false.
    if (.not. allocated(symbols_of_c)) then
      files = ''
      do i = 1, size(for_linker)
        if (ending_of(for_linker(i)%s) == 'a' .and. for_linker(i)%s(1:1) /= '-') files = files//' '//quoted(for_linker(i)%s)
      end do
      symbols_of_c = ''
      if (files /= '') then
        call run('nm -g -A --defined-only'//files//' 2> /dev/null | sed "s/:.* / /" > '//quoted(options%work//'/symbols'), status)
        call read_file(options%work//'/symbols', symbols_of_c, is_there)
        symbols_of_c = end_of_line//symbols_of_c
      end if
    end if
    do i = 1, place - 1
      answer = index(symbols_of_c, end_of_line//for_linker(i)%s//' '//name//'_'//end_of_line) > 0
      if (answer) return
    end do
  end function comes_from_c

  function completes(own, facts) result(answer)      ! a submodule of a module in the program
    character(len=*), intent(in) :: own, facts
    logical :: answer
    integer :: at, first, last, space
    answer = .false.
    if (len(own) == 0) return
    at = 1
    do while (at > 0)
      call next_line(own, at, first, last)
      if (index(own(first:last), 'submodule ') /= 1) cycle
      space = index(own(first + 10:last), ' ')
      answer = index(end_of_line//facts, end_of_line//'module '//own(first + 10:first + 8 + space)//end_of_line) > 0
      if (answer) return
    end do
  end function completes

  function binds_wanted(own, facts) result(answer)   ! a procedure with a name of C that the program calls and does not have
    character(len=*), intent(in) :: own, facts
    logical :: answer
    integer :: at, first, last
    answer = .false.
    if (index(end_of_line//own, end_of_line//'binds ') == 0) return
    at = 1
    do while (at > 0)
      call next_line(own, at, first, last)
      if (index(own(first:last), 'binds ') /= 1) cycle
      answer = index(end_of_line//facts, end_of_line//'wants '//own(first + 6:last)//end_of_line) > 0 .and. &
               index(end_of_line//facts, end_of_line//own(first:last)//end_of_line) == 0
      if (answer) return
    end do
  end function binds_wanted

  function provider(name, from) result(i)            ! the file with a module, 0: none
    character(len=*), intent(in) :: name
    integer, intent(in) :: from                      ! file that uses it
    integer :: i
    if (index(end_of_line//units(from)%facts, end_of_line//'module '//name//end_of_line) > 0) then
      i = from
      return
    end if
    do i = 1, size(units)
      if (index(end_of_line//units(i)%facts, end_of_line//'module '//name//end_of_line) > 0) return
    end do
    i = 0
  end function provider

  recursive function all_there(i) result(answer)     ! the modules a file uses
    integer, intent(in) :: i
    logical :: answer
    integer :: at, first, last, from
    answer = .true.
    if (units(i)%is_taken .or. units(i)%is_complete) return
    answer = .false.
    if (units(i)%is_incomplete) return
    units(i)%is_incomplete = .true.
    at = 1
    do while (at > 0)
      call next_line(units(i)%facts, at, first, last)
      if (index(units(i)%facts(first:last), 'use ') /= 1) cycle
      if (any(own_modules == units(i)%facts(first + 4:last))) cycle
      from = provider(units(i)%facts(first + 4:last), i)
      if (from == 0) return
      if (from == i) cycle
      if (.not. all_there(from)) return
    end do
    units(i)%is_complete = .true.
    units(i)%is_incomplete = .false.
    answer = .true.
  end function all_there

  recursive subroutine take(i, unit, facts)
    integer, intent(in) :: i, unit
    character(len=:), allocatable, intent(inout) :: facts
    character(len=:), allocatable :: line, name
    integer :: at, first, last, from, k, space
    if (units(i)%is_taken) return
    units(i)%is_taken = .true.
    call add_words(taken_words, lower(units(i)%source))
    at = 1
    if (len(units(i)%facts) == 0) return
    do while (at > 0)
      call next_line(units(i)%facts, at, first, last)
      line = units(i)%facts(first:last)
      if (index(line, 'procedure ') == 1) call add_word(taken_procedures, line(11:))
      if (index(line, 'use ') == 1) then
        from = provider(line(5:), i)
        if (from == 0) then
          if (any(own_modules == line(5:))) cycle
          call stop_with(units(i)%name//': no object file has the module '//line(5:))
        end if
        call take(from, unit, facts)
      else if (index(line, 'submodule ') == 1) then
        line = line(11:)
        space = index(line, ' ')
        name = line(:space - 1)
        from = provider(name, i)
        if (from > 0) call take(from, unit, facts)
        line = line(space + 1:)
        line = line(:index(line, ' ') - 1)
        if (line == name) cycle
        do k = 1, size(units)                        ! its parent
          if (index(end_of_line//units(k)%facts, end_of_line//'submodule '//name//' ') == 0) cycle
          if (index(units(k)%facts, ' '//line//end_of_line) > 0) call take(k, unit, facts)
        end do
      end if
    end do
    facts = facts//units(i)%facts
    write (unit) units(i)%source
    taken = taken + 1
    order(taken) = i
  end subroutine take

end program ffc
